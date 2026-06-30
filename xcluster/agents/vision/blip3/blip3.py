import torch
import json
from transformers import AutoModelForVision2Seq, AutoTokenizer, AutoImageProcessor, StoppingCriteria


BLIP3_ZOO = {
    'blip3-interleave': 'Salesforce/xgen-mm-phi3-mini-instruct-interleave-r-v1.5',
    'blip3-singleimg': 'Salesforce/xgen-mm-phi3-mini-instruct-singleimg-r-v1.5',

}


class BLIP3:
    def __init__(
            self,
            model_tag,
            device='cuda',
            temperature=0.1,
            do_sample=False,
            max_answer_tokens=1024,
            top_p=None,
            num_beams=1,
    ):
        self.model_tag = model_tag
        self.model_name = "BLIP-3:" + self.model_tag
        self.device = device

        self.temperature = temperature,
        self.do_sample = do_sample,
        self.top_p = top_p,
        self.num_beams = num_beams,
        self.max_answer_tokens = max_answer_tokens

        self.model = AutoModelForVision2Seq.from_pretrained(BLIP3_ZOO[model_tag],
                                                            trust_remote_code=True)

        self.tokenizer = AutoTokenizer.from_pretrained(BLIP3_ZOO[model_tag],
                                                       trust_remote_code=True,
                                                       use_fast=False,
                                                       legacy=False)

        self.image_processor = AutoImageProcessor.from_pretrained(BLIP3_ZOO[model_tag],
                                                                  trust_remote_code=True)

        self.tokenizer = self.model.update_special_tokens(self.tokenizer)

        self.model = self.model.to(device)
        self.model.eval()
        self.tokenizer.padding_side = "left"

    def __apply_prompt_template(self, prompt, single_img_mode=True):
        if single_img_mode:
            s = (
                '<|system|>\nA chat between a curious user and an artificial intelligence assistant. '
                "The assistant gives helpful, detailed, and polite answers to the user's questions.<|end|>\n"
                f'<|user|>\n<image>\n{prompt}<|end|>\n<|assistant|>\n'
            )
        else:
            s = (
                '<|system|>\nA chat between a curious user and an artificial intelligence assistant. '
                "The assistant gives helpful, detailed, and polite answers to the user's questions.<|end|>\n"
                f'<|user|>\n{prompt}<|end|>\n<|assistant|>\n'
            )
        return s


    def __query(self, raw_image, query, single_img_mode=True):
        image_list = []
        image_sizes = []

        image_list.append(self.image_processor([raw_image], image_aspect_ratio='anyres')["pixel_values"].cuda())
        image_sizes.append(raw_image.size)

        inputs = {
            "pixel_values": [image_list]
        }

        prompt = self.__apply_prompt_template(query, single_img_mode=single_img_mode)
        language_inputs = self.tokenizer([prompt], return_tensors="pt")

        inputs.update(language_inputs)

        for name, value in inputs.items():
            if isinstance(value, torch.Tensor):
                inputs[name] = value.cuda()


        generated_text = self.model.generate(
            **inputs, image_size=[image_sizes],
            pad_token_id=self.tokenizer.pad_token_id,
            temperature=0.05,
            do_sample=False, max_new_tokens=1024, top_p=None, num_beams=1,
            )

        prediction = self.tokenizer.decode(
            generated_text[0],
            skip_special_tokens=True
        ).split("<|end|>")[0]

        return prediction.strip()

    def get_model_name(self):
        return self.model_name

    def do_vqa(self, raw_image, prompt, single_img_mode=True):
        replied_text = self.__query(raw_image, prompt, single_img_mode)
        return replied_text


if __name__ == "__main__":
    """
    CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m my_agents.vision.blip3.blip3
    """
    from PIL import Image

    model = BLIP3(model_tag="blip3-interleave",
                  temperature=0.99,
                  do_sample=False,
                  max_answer_tokens=2048,
                  )

    sample_files = [
        "000000000139.jpg"
        "000000000139.jpg"
        "000000000139.jpg"
        "image.jpg"
    ]

    prompt1 = "Describe this image in detail."
    prompt2 = "Describe this image in one sentence."

    ppts = [prompt1, prompt1, prompt2, prompt2]
    for fbj in sample_files:
        sample = Image.open(fbj).convert('RGB')
        for pt in ppts:
            reply = model.do_vqa(
                sample,
                pt
            )
            print(f"|Q|: {pt}")
            print(f"|A|: {reply}\n\n")
