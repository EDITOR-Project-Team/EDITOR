import torch
import open_clip
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor
import numpy as np

class FitnessEvaluator:
    def __init__(self, prompt, alpha=0.5, beta=0.5):
        self.alpha = alpha
        self.beta = beta
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.prompt = prompt 
        
        model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai')
        model.eval()
        self.model = model.to(self.device)
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer('ViT-L-14')
        text_tokens = self.tokenizer([prompt]).to(self.device)
        with torch.no_grad():
            text_feat = self.model.encode_text(text_tokens)
            self.text_feature = text_feat / text_feat.norm(dim=-1, keepdim=True)

        self.ref_features = self._pre_select_references('mscoco_embeddings_fp32.pt', 10, 0.25)

    def _pre_select_references(self, pt_path, k, threshold):
        print(f"Retrieving reference images matching '{self.prompt}' from database...")
        data = torch.load(pt_path)
        dataset_embeds = data["embeddings"].to(self.device) 
        with torch.no_grad():
            sims = self.text_feature @ dataset_embeds.T
            sims = sims.squeeze(0)          
            mask = sims > threshold
            indices = torch.where(mask)[0]
            if len(indices) < k:
                _, indices = torch.topk(sims, k=k)
            selected_refs = dataset_embeds[indices]
            print(f"Retrieval complete. {len(selected_refs)} reference images selected.")
            return selected_refs

    def get_clip_score(self, image_tensor):
        image_tensor = image_tensor.permute(0, 3, 1, 2)
        pil_image = transforms.ToPILImage()(image_tensor.squeeze(0).cpu())
        image = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_feature = self.model.encode_image(image)
            similarity = torch.cosine_similarity(image_feature, self.text_feature).item()
        return similarity
        
    def get_photo_realness(self, image_tensor):
        image_tensor = image_tensor.permute(0, 3, 1, 2)
        pil_image = transforms.ToPILImage()(image_tensor.squeeze(0).cpu())
        image = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_feature = self.model.encode_image(image)
            image_feature /= image_feature.norm(dim=-1, keepdim=True)
            realness_scores = image_feature @ self.ref_features.T
            photo_realness = torch.max(realness_scores).item()
        return photo_realness
    
    def compute_fitness(self, image_tensor):
        clip_score = self.get_clip_score(image_tensor)
        photo_realness = self.get_photo_realness(image_tensor)
        fitness = self.alpha * clip_score + self.beta * photo_realness
        return fitness
