"""Optional 8B QLoRA GRPO pilot. Needs independent labelled training data.

Not an exact MetricReasoner reproduction: unverified hyperparameters are explicit
pilot defaults. Freeze every base weight; save only adapter artifacts.
"""
import argparse
import json
import hashlib
from pathlib import Path
from qpe.prompts import SYSTEM,prompt
from qpe.rewards import metric_reward,relative_reward


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',required=True);p.add_argument('--dev',required=True);p.add_argument('--out',required=True)
    p.add_argument('--model',default='Qwen/Qwen3-VL-8B-Instruct')
    p.add_argument('--steps',type=int,default=2);p.add_argument('--rank',type=int,default=16)
    p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--generations',type=int,default=4)
    p.add_argument('--relative',action='store_true')
    p.add_argument('--enable-training',action='store_true')
    a=p.parse_args()
    if not a.enable_training:
        raise SystemExit('Training disabled; pass --enable-training after checking independent data.')
    import torch
    from PIL import Image
    from datasets import Dataset,Image as HFImage,Sequence
    from transformers import AutoProcessor,AutoModelForImageTextToText,BitsAndBytesConfig
    from peft import LoraConfig,prepare_model_for_kbit_training,get_peft_model
    from trl import GRPOConfig,GRPOTrainer
    def read(path):
        root=Path(path).resolve().parent
        rows=[]
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            if not line.strip(): continue
            r=json.loads(line)
            if r['source'].lower() in {'quantiphy','metric-bench','metricbench'}:
                raise ValueError('Use independently sourced train/dev data, not benchmark evaluation sets')
            images=[str((root/x).resolve()) for x in r['images']]
            if not images or any(not Path(x).is_file() for x in images):
                raise ValueError('Missing visual input')
            if len(images)!=len(r['times']):
                raise ValueError('Timestamp count does not match images')
            content=[]
            for t in r['times']:
                content.extend([{'type':'text','text':f'Frame at {t} s:'},{'type':'image'}])
            content.append({'type':'text','text':prompt(r['question'],r['prior'],r['times'])})
            rows.append(dict(prompt=[{'role':'system','content':SYSTEM},{'role':'user','content':content}],
                             images=images,answer=float(r['answer']),scene_id=str(r['scene_id'])))
        return rows
    train,dev=read(a.train),read(a.dev)
    if not train or not dev or set(r['scene_id'] for r in train)&set(r['scene_id'] for r in dev):
        raise ValueError('Train and development must be nonempty and scene-disjoint')
    def hashes(rows):
        return {hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in {p for r in rows for p in r['images']}}
    if hashes(train)&hashes(dev):
        raise ValueError('Exact duplicate images in train and dev')
    def ds(rows):
        return Dataset.from_list(rows).cast_column('images',Sequence(HFImage()))
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory<35*2**30:
        raise RuntimeError('Start GRPO pilot on A100 40/80 GB; Kaggle T4 is inference first.')
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor=AutoProcessor.from_pretrained(a.model,trust_remote_code=False)
    model=AutoModelForImageTextToText.from_pretrained(a.model,device_map={'':0},
        torch_dtype=dtype,attn_implementation='sdpa',trust_remote_code=False,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
          bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype))
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
    model=get_peft_model(model,LoraConfig(r=a.rank,lora_alpha=2*a.rank,lora_dropout=.05,
        task_type='CAUSAL_LM',
        target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'))
    trainable=[(n,p.numel()) for n,p in model.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in n for n,_ in trainable):
        raise RuntimeError('Base parameter unexpectedly trainable or no LoRA attached')
    print('Trainable adapter parameters:',sum(n for _,n in trainable))
    cfg=GRPOConfig(output_dir=a.out,max_steps=a.steps,learning_rate=a.lr,num_generations=a.generations,
        per_device_train_batch_size=1,gradient_accumulation_steps=a.generations,
        max_prompt_length=None,max_completion_length=256,use_vllm=False,
        gradient_checkpointing=True,bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,
        logging_steps=1,save_steps=max(1,min(50,a.steps)),report_to='none',remove_unused_columns=False)
    trainer=GRPOTrainer(model=model,processing_class=processor,args=cfg,
        reward_funcs=relative_reward if a.relative else metric_reward,train_dataset=ds(train),eval_dataset=ds(dev))
    trainer.train()
    trainer.save_model(str(Path(a.out)/'adapter'))
    processor.save_pretrained(str(Path(a.out)/'adapter'))


if __name__=='__main__':
    main()
