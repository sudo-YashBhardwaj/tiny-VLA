"""
Dataset generation engine for wheel loader VLA training.
Extracts frames from videos, detects relevant scenes, and generates VQA pairs.
"""

import os
import json
import random
import cv2
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
import yt_dlp
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
import sys
import types
import importlib.util

if "flash_attn" not in sys.modules:
    flash_attn_module = types.ModuleType("flash_attn")
    flash_attn_module.__spec__ = importlib.util.spec_from_loader("flash_attn", loader=None)
    flash_attn_module.__name__ = "flash_attn"
    sys.modules["flash_attn"] = flash_attn_module


@dataclass
class PileCandidate:
    bbox: List[float]
    label: str
    area_ratio: float
    center_y_norm: float
    center_x_norm: float
    is_close: bool
    touches_edge: bool
    score: float = 0.0


@dataclass
class PileInfo:
    bbox: List[float]
    material: str
    position: str
    depth: str
    coords_str: str
    confidence: str


@dataclass
class FrameAnalysis:
    is_relevant: bool
    pile: Optional[PileInfo]
    bucket_state: str
    truck_info: Optional[Dict]
    has_person: bool
    caption: str
    rejection_reason: str
    all_candidates: List[PileCandidate] = field(default_factory=list)


class DataEngine:
    """Dataset generation engine for wheel loader VLA training."""
    
    PILE_KEYWORDS = ["pile", "dirt", "gravel", "sand", "soil", "rock", "mound", "heap", "aggregate", "stones", "earth"]
    TRUCK_KEYWORDS = ["dump truck", "truck", "lorry", "tipper", "hauler"]
    
    MIN_PILE_AREA_RATIO = 0.03
    MAX_PILE_AREA_RATIO = 0.70
    MIN_PILE_ASPECT_RATIO = 0.3
    MAX_PILE_ASPECT_RATIO = 5.0
    
    CLOSE_PILE_Y_THRESHOLD = 0.45
    FAR_PILE_Y_THRESHOLD = 0.30
    EDGE_TOLERANCE_RATIO = 0.02
    SKY_Y_THRESHOLD = 0.20
    
    BUCKET_ZONE = {"x_min": 0.30, "x_max": 0.70, "y_min": 0.65, "y_max": 1.0}
    BUCKET_OVERLAP_THRESHOLD = 0.65
    
    def __init__(self, florence_model_name: str = "microsoft/Florence-2-large-ft"):
        print(f"Loading Florence-2: {florence_model_name}")
        self.processor = AutoProcessor.from_pretrained(florence_model_name, trust_remote_code=True)
        self.florence_model = AutoModelForCausalLM.from_pretrained(
            florence_model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            attn_implementation="eager"
        )
        if torch.cuda.is_available():
            self.florence_model = self.florence_model.cuda()
            print("Model on CUDA")
        else:
            print("Model on CPU")
    
    def _run_florence(self, pil_image: Image.Image, task: str, text_input: str = "") -> Any:
        prompt = task + text_input
        inputs = self.processor(text=prompt, images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.florence_model.device) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
        
        with torch.no_grad():
            generated_ids = self.florence_model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=512,
                num_beams=3,
                use_cache=False,
            )
        
        result_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        return self.processor.post_process_generation(
            result_text, task=task, image_size=(pil_image.width, pil_image.height)
        )
    
    def _run_florence_grounding(self, pil_image: Image.Image) -> Dict:
        text_input = "pile of dirt. pile of gravel. pile of sand. pile of rocks. mound. heap."
        result = self._run_florence(pil_image, "<CAPTION_TO_PHRASE_GROUNDING>", text_input)
        return result.get("<CAPTION_TO_PHRASE_GROUNDING>", {"bboxes": [], "labels": []})
    
    def _run_florence_caption(self, pil_image: Image.Image) -> str:
        result = self._run_florence(pil_image, "<MORE_DETAILED_CAPTION>")
        caption = result.get("<MORE_DETAILED_CAPTION>", "")
        return caption.replace("bulldozer", "wheel loader").replace("road roller", "loader bucket")
    
    def _run_florence_vqa(self, pil_image: Image.Image, question: str) -> str:
        result = self._run_florence(pil_image, "<VQA>", question)
        return result.get("<VQA>", "")
    
    def _parse_bbox(self, bbox: Any) -> Optional[List[float]]:
        try:
            if hasattr(bbox, 'tolist'):
                bbox = bbox.tolist()
            elif hasattr(bbox, '__iter__') and not isinstance(bbox, (str, dict)):
                bbox = list(bbox)
            if len(bbox) >= 4:
                x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                if x2 > x1 and y2 > y1 and x1 >= 0 and y1 >= 0:
                    return [x1, y1, x2, y2]
        except (ValueError, TypeError, IndexError):
            pass
        return None
    
    def _create_pile_candidate(self, bbox: List[float], label: str,
                               image_width: int, image_height: int) -> PileCandidate:
        x1, y1, x2, y2 = bbox
        area_ratio = (x2 - x1) * (y2 - y1) / (image_width * image_height)
        center_x_norm = (x1 + x2) / 2 / image_width
        center_y_norm = (y1 + y2) / 2 / image_height
        is_close = center_y_norm > self.CLOSE_PILE_Y_THRESHOLD
        
        edge_tol_x = self.EDGE_TOLERANCE_RATIO * image_width
        edge_tol_y = self.EDGE_TOLERANCE_RATIO * image_height
        touches_edge = (x1 < edge_tol_x or x2 > image_width - edge_tol_x or
                       y1 < edge_tol_y or y2 > image_height - edge_tol_y)
        
        return PileCandidate(bbox=bbox, label=label, area_ratio=area_ratio,
                            center_y_norm=center_y_norm, center_x_norm=center_x_norm,
                            is_close=is_close, touches_edge=touches_edge)
    
    def _compute_pile_score(self, candidate: PileCandidate) -> float:
        score = candidate.center_y_norm * 40
        if 0.10 <= candidate.area_ratio <= 0.25:
            score += 30
        elif 0.05 <= candidate.area_ratio <= 0.40:
            score += 20
        else:
            score += 10
        score += (1 - abs(candidate.center_x_norm - 0.5) * 2) * 20
        if candidate.touches_edge and not candidate.is_close:
            score -= 15
        candidate.score = score
        return score
    
    def _validate_pile_candidate(self, candidate: PileCandidate,
                                 image_width: int, image_height: int) -> Tuple[bool, str]:
        bbox = candidate.bbox
        x1, y1, x2, y2 = bbox
        y1_norm = y1 / image_height
        
        if candidate.area_ratio < self.MIN_PILE_AREA_RATIO:
            return False, f"too_small ({candidate.area_ratio:.1%})"
        if candidate.area_ratio > self.MAX_PILE_AREA_RATIO:
            return False, f"too_large ({candidate.area_ratio:.1%})"
        
        aspect = (x2 - x1) / (y2 - y1) if (y2 - y1) > 0 else 0
        if aspect < self.MIN_PILE_ASPECT_RATIO:
            return False, f"too_tall ({aspect:.2f})"
        if aspect > self.MAX_PILE_ASPECT_RATIO:
            return False, f"too_wide ({aspect:.2f})"
        
        if candidate.center_y_norm < self.FAR_PILE_Y_THRESHOLD:
            if y1_norm < self.SKY_Y_THRESHOLD:
                return False, "likely_sky_mountain"
            if candidate.touches_edge:
                return False, "far_pile_at_edge"
        elif candidate.is_close:
            bucket_overlap = self._compute_bucket_zone_overlap(bbox, image_width, image_height)
            if bucket_overlap > self.BUCKET_OVERLAP_THRESHOLD:
                return False, f"bucket_contents ({bucket_overlap:.0%})"
        
        return True, "valid"
    
    def _compute_bucket_zone_overlap(self, bbox: List[float], image_width: int, image_height: int) -> float:
        bz_x1 = self.BUCKET_ZONE["x_min"] * image_width
        bz_x2 = self.BUCKET_ZONE["x_max"] * image_width
        bz_y1 = self.BUCKET_ZONE["y_min"] * image_height
        bz_y2 = self.BUCKET_ZONE["y_max"] * image_height
        
        x1, y1, x2, y2 = bbox
        ix1, iy1 = max(x1, bz_x1), max(y1, bz_y1)
        ix2, iy2 = min(x2, bz_x2), min(y2, bz_y2)
        
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        intersection = (ix2 - ix1) * (iy2 - iy1)
        bbox_area = (x2 - x1) * (y2 - y1)
        return intersection / bbox_area if bbox_area > 0 else 0.0
    
    def _detect_bucket_state(self, pil_image: Image.Image, caption: str) -> str:
        """
        CONSERVATIVE bucket detection.
        Default = "unknown" unless STRONG evidence.
        """
        caption_lower = caption.lower()
        
        # Caption-based (most reliable)
        empty_phrases = ["empty bucket", "bucket is empty", "lowered bucket", "bucket lowered",
                        "approaching pile", "ready to scoop", "bucket on ground"]
        for phrase in empty_phrases:
            if phrase in caption_lower:
                return "empty"
        
        full_phrases = ["full bucket", "bucket full", "loaded bucket", "bucket loaded",
                       "carrying material", "transporting", "bucket filled", "hauling"]
        for phrase in full_phrases:
            if phrase in caption_lower:
                return "full"
        
        # VQA - ask about bucket position (more reliable than content)
        answer1 = self._run_florence_vqa(pil_image, "Is the bucket raised up high or lowered to the ground?").lower()
        
        bucket_raised = any(w in answer1 for w in ["raised", "high", "up", "lifted", "elevated"])
        bucket_lowered = any(w in answer1 for w in ["lowered", "ground", "down", "low", "floor"])
        
        # Ask about visible material IN the bucket
        answer2 = self._run_florence_vqa(pil_image, "Is the bucket empty or does it have dirt in it?").lower()
        
        # Parse answer2 carefully - check empty FIRST
        is_empty = (answer2.startswith("empty") or "is empty" in answer2 or 
                   "bucket is empty" in answer2 or answer2.startswith("the bucket is empty"))
        has_dirt = ("has dirt" in answer2 or "dirt in" in answer2 or 
                   "has material" in answer2 or "full" in answer2) and not is_empty
        
        # Decision logic - CONSERVATIVE
        if is_empty:
            return "empty"
        if bucket_lowered and not has_dirt:
            return "empty"
        if bucket_raised and has_dirt:
            return "full"
        if has_dirt and not bucket_lowered:
            return "full"
        
        # Default: unknown
        return "unknown"
    
    def _detect_truck(self, caption: str, image_width: int, image_height: int) -> Optional[Dict]:
        """Caption-based truck detection (grounding was unreliable)."""
        caption_lower = caption.lower()
        
        if "dump truck" in caption_lower or "dumper" in caption_lower or "tipper" in caption_lower:
            # Try to get position from caption
            if "left" in caption_lower:
                return {"position": "left"}
            elif "right" in caption_lower:
                return {"position": "right"}
            else:
                return {"position": "nearby"}
        
        return None
    
    def _detect_person(self, caption: str) -> bool:
        """Caption-based person detection."""
        caption_lower = caption.lower()
        person_phrases = ["worker", "person standing", "person walking", "person nearby",
                         "man standing", "operator", "people"]
        return any(phrase in caption_lower for phrase in person_phrases)
    
    def _verify_pile_with_vqa(self, pil_image: Image.Image, candidate: PileCandidate) -> Tuple[bool, str]:
        # Skip VQA for obvious large close piles
        if (candidate.is_close and candidate.area_ratio > 0.10 and 
            0.2 < candidate.center_x_norm < 0.8):
            return True, self._clean_material(candidate.label)
        
        answer = self._run_florence_vqa(pil_image, "Is there a pile of dirt, gravel, or sand that can be scooped?").lower()
        
        if any(neg in answer for neg in ["no ", "no,", "not ", "cannot"]):
            return False, ""
        if any(pos in answer for pos in ["yes", "pile", "mound"]):
            return True, self._clean_material(candidate.label)
        if candidate.score > 50:
            return True, self._clean_material(candidate.label)
        return False, ""
    
    def _get_material_from_caption(self, caption: str) -> str:
        caption_lower = caption.lower()
        if any(w in caption_lower for w in ["gravel", "crushed stone"]):
            return "gravel"
        if "sand" in caption_lower:
            return "sand"
        if any(w in caption_lower for w in ["dirt", "soil", "earth"]):
            return "dirt"
        if any(w in caption_lower for w in ["rock", "stones", "boulder"]):
            return "rocks"
        return "material"
    
    def _compute_scene_change(self, frame: Any, prev_frame_gray: Optional[Any]) -> Tuple[float, Any]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray, (160, 90))
        if prev_frame_gray is None:
            return 1.0, gray_small
        diff = cv2.absdiff(gray_small, prev_frame_gray)
        return (diff > 30).sum() / diff.size, gray_small
    
    def _get_position_description(self, bbox: List[float], image_width: int, image_height: int) -> Tuple[str, str]:
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        h_pos = "left" if cx < image_width * 0.33 else ("right" if cx > image_width * 0.67 else "center")
        depth = "far" if cy < image_height * 0.4 else ("close" if cy > image_height * 0.7 else "ahead")
        return h_pos, depth
    
    def _clean_material(self, material: str) -> str:
        cleaned = material.lower()
        for r in ["pile of ", " pile", "pile", "mound of ", "heap of ", "large ", "on ground"]:
            cleaned = cleaned.replace(r, "")
        cleaned = cleaned.strip()
        return cleaned if cleaned and cleaned not in ["of", "the", "a", ""] else "material"
    
    def _analyze_frame(self, pil_image: Image.Image, debug: bool = False) -> FrameAnalysis:
        image_width = pil_image.width
        image_height = pil_image.height
        
        caption = self._run_florence_caption(pil_image)
        caption_lower = caption.lower()
        
        if any(t in caption_lower for t in ["face", "selfie", "portrait"]):
            return FrameAnalysis(is_relevant=False, pile=None, bucket_state="unknown",
                               truck_info=None, has_person=False, caption=caption,
                               rejection_reason="face_detected")
        
        grounding_result = self._run_florence_grounding(pil_image)
        bboxes = grounding_result.get("bboxes", [])
        labels = grounding_result.get("labels", [])
        
        if debug:
            print(f"    Caption: {caption[:80]}...")
            print(f"    Grounding: {labels}")
        
        bucket_state = self._detect_bucket_state(pil_image, caption)
        truck_info = self._detect_truck(caption, image_width, image_height)
        has_person = self._detect_person(caption)
        
        if debug:
            print(f"    Bucket: {bucket_state}, Truck: {truck_info}, Person: {has_person}")
        
        # Pile detection
        candidates = []
        for i, label in enumerate(labels):
            if any(kw in label.lower() for kw in self.PILE_KEYWORDS) and i < len(bboxes):
                bbox = self._parse_bbox(bboxes[i])
                if bbox:
                    candidates.append(self._create_pile_candidate(bbox, label, image_width, image_height))
        
        valid_candidates = []
        rejection_reasons = []
        
        for candidate in candidates:
            is_valid, reason = self._validate_pile_candidate(candidate, image_width, image_height)
            if debug:
                print(f"      {'✓' if is_valid else '✗'} {candidate.label[:20]}: {reason}")
            if is_valid:
                self._compute_pile_score(candidate)
                valid_candidates.append(candidate)
            else:
                rejection_reasons.append(f"{candidate.label[:15]}: {reason}")
        
        valid_candidates.sort(key=lambda c: c.score, reverse=True)
        
        verified_pile = None
        for candidate in valid_candidates[:2]:
            vqa_verified, material = self._verify_pile_with_vqa(pil_image, candidate)
            if vqa_verified:
                caption_material = self._get_material_from_caption(caption)
                if caption_material != "material":
                    material = caption_material
                
                h_pos, depth = self._get_position_description(candidate.bbox, image_width, image_height)
                coords_str = f"[{candidate.bbox[0]:.0f}, {candidate.bbox[1]:.0f}, {candidate.bbox[2]:.0f}, {candidate.bbox[3]:.0f}]"
                confidence = "high" if candidate.score > 60 else ("medium" if candidate.score > 40 else "low")
                
                verified_pile = PileInfo(bbox=candidate.bbox, material=material, position=h_pos,
                                        depth=depth, coords_str=coords_str, confidence=confidence)
                if debug:
                    print(f"    VERIFIED: {material} at {coords_str}")
                break
        
        # Relevance: Need PILE or (FULL bucket + truck)
        is_relevant = False
        rejection_reason = ""
        
        if verified_pile:
            is_relevant = True
        elif bucket_state == "full" and truck_info:
            # Full bucket + truck = dump scenario (no pile needed)
            is_relevant = True
        elif bucket_state == "full":
            # Full bucket alone - accept but note no pile
            is_relevant = True
        else:
            rejection_reason = "; ".join(rejection_reasons[:3]) if rejection_reasons else "no_valid_pile"
        
        # Reject driving scenes
        road_words = ["road", "path", "street", "highway", "driving", "traveling"]
        if sum(1 for w in road_words if w in caption_lower) >= 2 and not verified_pile and bucket_state != "full":
            is_relevant = False
            rejection_reason = "driving_scene"
        
        return FrameAnalysis(is_relevant=is_relevant, pile=verified_pile, bucket_state=bucket_state,
                           truck_info=truck_info, has_person=has_person, caption=caption,
                           rejection_reason=rejection_reason, all_candidates=candidates)
    
    def _generate_vqa_pairs(self, analysis: FrameAnalysis, image_width: int, image_height: int) -> List[Dict]:
        pairs = []
        pile = analysis.pile
        bucket_state = analysis.bucket_state
        truck_info = analysis.truck_info
        
        if analysis.has_person:
            pairs.append({"instruction": "Are there any safety hazards?",
                         "response": "Warning: Person detected in work area. Stop and ensure area is clear. <SAFETY_ALERT>"})
        
        if bucket_state == "full":
            material = pile.material if pile else "material"
            if truck_info:
                pairs.append({"instruction": "What should I do next?",
                             "response": f"Bucket is full. Dump the {material} into the truck on the {truck_info['position']}. <ACTION_DUMP>"})
            else:
                pairs.append({"instruction": "What should I do next?",
                             "response": f"Bucket is full of {material}. Transport to dump location. <ACTION_TRANSPORT>"})
            pairs.append({"instruction": "Should I dig more?",
                         "response": "No, bucket is already full. Dump the load first."})
        
        elif bucket_state == "empty" and pile:
            pos = f"on the {pile.position}, {pile.depth}"
            pairs.append({"instruction": "What should I do next?",
                         "response": f"Bucket is empty. Approach the {pile.material} pile {pos} at {pile.coords_str}. <ACTION_APPROACH>"})
            pairs.append({"instruction": "Is the bucket empty?",
                         "response": "Yes, the bucket is empty and ready to load."})
        
        if pile:
            pos = f"on the {pile.position}, {pile.depth}"
            if bucket_state == "unknown":
                pairs.append({"instruction": "What should I do next?",
                             "response": f"Target the {pile.material} pile {pos} at {pile.coords_str}. <ACTION_APPROACH>"})
            
            pairs.append({"instruction": "Where should I dig next?",
                         "response": f"Dig the {pile.material} pile {pos} at coordinates {pile.coords_str}. <ACTION_APPROACH>"})
            pairs.append({"instruction": "Identify the digging target.",
                         "response": f"Target: {pile.material} pile at {pile.coords_str}, {pile.position}, {pile.depth}. Confidence: {pile.confidence}."})
            pairs.append({"instruction": "How do I fill the bucket?",
                         "response": f"1. Lower bucket to ground level\n2. Drive forward into the {pile.material} pile\n3. Curl bucket upward while pushing\n4. Raise bucket once full\n<ACTION_SCOOP>"})
        
        if truck_info and bucket_state != "full":
            pairs.append({"instruction": "Is there a truck nearby?",
                         "response": f"Yes, dump truck on the {truck_info['position']}. Load bucket first, then dump there."})
        
        if analysis.caption and len(analysis.caption) > 30:
            pairs.append({"instruction": "Describe what you see.", "response": analysis.caption})
        
        return pairs
    
    def download_video(self, url: str, output_path: str) -> bool:
        try:
            with yt_dlp.YoutubeDL({'format': 'best[height<=720][ext=mp4]/best[height<=720]/best', 'outtmpl': output_path}) as ydl:
                ydl.download([url])
            return True
        except Exception as e:
            print(f"Download failed: {e}")
            return False
    
    def process_video(self, video_path: str, output_dir: str, sample_fps: float = 0.2,
                     max_frames: int = 200, skip_start_pct: float = 0.05, skip_end_pct: float = 0.05,
                     scene_change_threshold: float = 0.12, vqa_pairs_per_frame: int = 2, debug: bool = False) -> int:
        os.makedirs(output_dir, exist_ok=True)
        frames_dir = os.path.join(output_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        
        dataset_path = os.path.join(output_dir, "dataset.json")
        existing_dataset = []
        if os.path.exists(dataset_path):
            with open(dataset_path, "r") as f:
                existing_dataset = json.load(f)
            print(f"Found existing: {len(existing_dataset)} samples")
        
        existing_frame_count = len([f for f in os.listdir(frames_dir) if f.endswith('.jpg')]) if os.path.exists(frames_dir) else 0
        if existing_frame_count >= max_frames:
            print(f"Already have {existing_frame_count} frames")
            return len(existing_dataset)
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open {video_path}")
            return len(existing_dataset)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video: {total_frames / fps / 60:.1f} min, {fps:.1f} FPS")
        print(f"v9: Conservative bucket detection")
        
        start_frame = int(total_frames * skip_start_pct)
        end_frame = int(total_frames * (1 - skip_end_pct))
        frame_interval = max(1, int(fps / sample_fps))
        
        prev_frame_gray = None
        saved_count = existing_frame_count
        dataset = existing_dataset.copy()
        current_frame = start_frame
        
        stats = {"checked": 0, "scene_skip": 0, "rejected": 0, "saved": 0,
                "verified_pile": 0, "bucket_full": 0, "bucket_empty": 0, "bucket_unknown": 0,
                "with_truck": 0, "with_person": 0, "rejection_reasons": {}}
        
        while current_frame < end_frame and saved_count < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            if not ret:
                break
            
            stats["checked"] += 1
            change_ratio, gray_small = self._compute_scene_change(frame, prev_frame_gray)
            if change_ratio < scene_change_threshold:
                stats["scene_skip"] += 1
                current_frame += frame_interval
                continue
            
            prev_frame_gray = gray_small
            pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            if debug:
                print(f"\n  Frame {current_frame}:")
            
            analysis = self._analyze_frame(pil_image, debug=debug)
            
            if not analysis.is_relevant:
                stats["rejected"] += 1
                reason = analysis.rejection_reason.split(";")[0].strip() if analysis.rejection_reason else "unknown"
                reason_key = reason.split(":")[0].strip() if ":" in reason else reason
                stats["rejection_reasons"][reason_key] = stats["rejection_reasons"].get(reason_key, 0) + 1
                if debug:
                    print(f"    REJECTED: {reason}")
                current_frame += frame_interval
                continue
            
            if analysis.pile:
                stats["verified_pile"] += 1
            if analysis.bucket_state == "full":
                stats["bucket_full"] += 1
            elif analysis.bucket_state == "empty":
                stats["bucket_empty"] += 1
            else:
                stats["bucket_unknown"] += 1
            if analysis.truck_info:
                stats["with_truck"] += 1
            if analysis.has_person:
                stats["with_person"] += 1
            
            pile_info = f"pile={analysis.pile.material}@{analysis.pile.confidence}" if analysis.pile else "no_pile"
            print(f"  ✓ Frame {current_frame}: {pile_info}, bucket={analysis.bucket_state}")
            
            frame_path = os.path.join(frames_dir, f"frame_{saved_count:06d}.jpg")
            if not os.path.exists(frame_path):
                cv2.imwrite(frame_path, frame)
            
            all_pairs = self._generate_vqa_pairs(analysis, pil_image.width, pil_image.height)
            if not all_pairs:
                current_frame += frame_interval
                continue
            
            selected = random.sample(all_pairs, min(vqa_pairs_per_frame, len(all_pairs)))
            for pair in selected:
                dataset.append({
                    "id": f"frame_{saved_count:06d}_{len(dataset)}",
                    "image": frame_path,
                    "conversations": [{"from": "human", "value": pair["instruction"]},
                                     {"from": "gpt", "value": pair["response"]}]
                })
            
            saved_count += 1
            stats["saved"] += 1
            current_frame += frame_interval
            
            if saved_count % 10 == 0:
                print(f"  Progress: {(current_frame - start_frame) / (end_frame - start_frame) * 100:.0f}% | Saved: {saved_count}")
        
        cap.release()
        
        with open(dataset_path, "w") as f:
            json.dump(dataset, f, indent=2)
        
        print(f"\n{'='*50}")
        print("STATS (v9):")
        print(f"  Checked: {stats['checked']}, Scene skip: {stats['scene_skip']}")
        print(f"  Rejected: {stats['rejected']}, Saved: {stats['saved']}")
        print(f"  Verified piles: {stats['verified_pile']}")
        print(f"  Bucket: full={stats['bucket_full']}, empty={stats['bucket_empty']}, unknown={stats['bucket_unknown']}")
        print(f"  Truck: {stats['with_truck']}, Person: {stats['with_person']}")
        
        if stats["rejection_reasons"]:
            print(f"\n  Top rejection reasons:")
            for reason, count in sorted(stats["rejection_reasons"].items(), key=lambda x: -x[1])[:5]:
                print(f"    {reason}: {count}")
        
        return len(dataset)


def _discover_videos(videos_dir: str) -> List[str]:
    if not os.path.exists(videos_dir):
        return []
    exts = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    return sorted([os.path.join(videos_dir, f) for f in os.listdir(videos_dir)
                   if any(f.lower().endswith(e) for e in exts)])


def _resolve_video_path(entry: str, output_dir: str, videos_dir: str) -> Optional[Tuple[str, str]]:
    if os.path.exists(entry):
        return entry, os.path.join(output_dir, os.path.splitext(os.path.basename(entry))[0])
    
    if entry.startswith("http"):
        vid = entry.split("watch?v=")[-1].split("&")[0] if "watch?v=" in entry else entry.split("/")[-1]
        vdir = os.path.join(output_dir, f"video_{vid}")
        for path in [os.path.join(videos_dir, f"{vid}.mp4"), os.path.join(vdir, f"{vid}.mp4")]:
            if os.path.exists(path):
                return path, vdir
        print(f"Video {vid}.mp4 not found")
        return None
    
    potential = os.path.join(videos_dir, entry)
    if os.path.exists(potential):
        return potential, os.path.join(output_dir, os.path.splitext(os.path.basename(entry))[0])
    return None


def main():
    import argparse
    parser = argparse.ArgumentParser(description="VLA Dataset Generator v9")
    parser.add_argument("--videos", default="data/videos.txt")
    parser.add_argument("--videos-dir", default="data/videos")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--fps", type=float, default=0.2)
    parser.add_argument("--max-frames", type=int, default=200)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    
    entries = []
    if os.path.exists(args.videos):
        with open(args.videos) as f:
            entries = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    if not entries:
        entries = _discover_videos(args.videos_dir)
    if not entries:
        print("No videos found")
        return
    
    print(f"Processing {len(entries)} videos (v9)")
    engine = DataEngine()
    os.makedirs(args.output, exist_ok=True)
    all_data = []
    
    for idx, entry in enumerate(entries, 1):
        print(f"\n{'='*60}\n[{idx}/{len(entries)}] {entry}\n{'='*60}")
        result = _resolve_video_path(entry, args.output, args.videos_dir)
        if not result:
            continue
        video_path, video_dir = result
        os.makedirs(video_dir, exist_ok=True)
        engine.process_video(video_path, video_dir, sample_fps=args.fps,
                           max_frames=args.max_frames, debug=args.debug)
        ds_path = os.path.join(video_dir, "dataset.json")
        if os.path.exists(ds_path):
            with open(ds_path) as f:
                all_data.extend(json.load(f))
    
    with open(os.path.join(args.output, "dataset.json"), "w") as f:
        json.dump(all_data, f, indent=2)
    print(f"\n{'='*60}\nCOMPLETE: {len(all_data)} samples (v9)")


if __name__ == "__main__":
    main()