"""Text -> Grounding DINO boxes. Inputs are RGB and configured text only."""
from pathlib import Path
import json

import numpy as np
from PIL import Image


class TextDetector:
    def __init__(self, device='cuda'):
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.torch = torch
        self.device = device
        root = Path(__file__).resolve().parents[1]
        runtime = json.loads((root/'config/perception_runtime.json').read_text())
        model = root.parent/runtime['text_detector_model_relative_to_workspace']
        self.processor = AutoProcessor.from_pretrained(str(model), local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(model), local_files_only=True).to(device).eval()
        self.config = json.loads((root/'config/text_prompts.json').read_text())

    def candidates(self, rgb):
        image = Image.fromarray(rgb)
        candidates = {}
        for name, spec in self.config['targets'].items():
            text = spec['text'].strip().lower()
            if not text.endswith('.'): text += '.'
            inputs = self.processor(images=image, text=text, return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                outputs = self.model(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=spec['box_threshold'],
                text_threshold=spec['text_threshold'], target_sizes=[image.size[::-1]])[0]
            proposals = [{'box': box.tolist(), 'score': float(score), 'label': label}
                         for box, score, label in zip(result['boxes'].cpu(),
                             result['scores'].cpu(), result['labels'])]
            proposals.sort(key=lambda p: p['score'], reverse=True)
            print('TEXT_DETECTIONS '+json.dumps({'target':name,'text':text,'proposals':proposals}),flush=True)
            if not proposals:
                raise RuntimeError(f'No text detection for {name}: {text}')
            chosen = proposals[0]
            box = np.array(chosen['box'])
            box[0::2] = np.clip(box[0::2], 0, rgb.shape[1]-1)
            box[1::2] = np.clip(box[1::2], 0, rgb.shape[0]-1)
            candidates[name] = {'box':box.tolist(), 'point':((box[:2]+box[2:])/2).tolist(),
                'text_prompt':text, 'detector_score':chosen['score'],
                'detected_label':chosen['label'], 'proposals':proposals,
                'prompt_source':'Grounding DINO from RGB and text; no color rules or GT'}
        return candidates
