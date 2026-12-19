class VLM:
    def __init__(self, model_id, revision='main', adapter=None, int4=False, max_tokens=512):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
        from huggingface_hub import model_info
        self.torch = torch
        self.max_tokens = max_tokens
        if not torch.cuda.is_available():
            raise RuntimeError('GPU required for model inference')
        from pathlib import Path
        self.revision = revision if Path(model_id).exists() else model_info(model_id,revision=revision).sha
        self.processor = AutoProcessor.from_pretrained(model_id,revision=self.revision,trust_remote_code=False)
        caps = [torch.cuda.get_device_properties(i).total_memory//(1024**3)-2 for i in range(torch.cuda.device_count())]
        kwargs = dict(torch_dtype=torch.float16, device_map='auto', max_memory={i:f'{gb}GiB' for i,gb in enumerate(caps)}, attn_implementation='sdpa', trust_remote_code=False)
        if int4:
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id,revision=self.revision,**kwargs)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model,adapter)
        self.model.eval()
        self.device = self.model.get_input_embeddings().weight.device

    def generate(self, frames, times, text, system):
        content = []
        for frame,t in zip(frames,times):
            content.extend([{'type':'text','text':f'Frame at {t:.6f} s:'},{'type':'image','image':frame}])
        content.append({'type':'text','text':text})
        messages = [{'role':'system','content':system},{'role':'user','content':content}]
        rendered = self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs = self.processor(text=[rendered],images=frames,padding=True,return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs,max_new_tokens=self.max_tokens,do_sample=False)
        return self.processor.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
