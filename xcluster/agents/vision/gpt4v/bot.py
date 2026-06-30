import base64
import requests
import os
import time


class GPT4V:
    def __init__(
            self,
            model_tag='gpt-4o',
            device='cuda',
            temperature=0.1,
            do_sample=False,
            max_answer_tokens=900,
            top_p=None,
            num_beams=1,
    ):
        self.model_tag = model_tag
        self.device = 'cuda'
        self.temperature = temperature,
        self.do_sample = do_sample,
        self.top_p = top_p,
        self.num_beams = num_beams,
        self.max_answer_tokens = max_answer_tokens

        self.model = model_tag
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer {}".format(os.environ["OPENAI_API_KEY"])
        }

    def __prepare_payload(self, x_base64, query):
        payload = {
            "model": self.model_tag,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"{query}"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{x_base64}"
                            }
                        }
                    ]
                }
            ],
            "max_tokens": self.max_answer_tokens
        }
        return payload

    def __encode_image(self, image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def __query(self, payload):
        return requests.post("https://api.openai.com/v1/chat/completions", headers=self.headers, json=payload)

    def get_model_name(self):
        return self.model_tag

    def do_vqa(self, image_path, prompt, max_retries=10, wait_time=5):
        x_base64 = self.__encode_image(image_path)
        payload = self.__prepare_payload(x_base64, prompt)

        retries = 0
        while retries < max_retries:
            try:
                response = self.__query(payload)
                response.raise_for_status()
                reply = response.json()
                answer = reply['choices'][0]['message']['content']
                return answer
            except requests.exceptions.JSONDecodeError as e:
                print(f"JSONDecodeError encountered: {e}")
                retries += 1
                print(f"Retrying... Attempt {retries} of {max_retries}")
                time.sleep(wait_time)
            except requests.exceptions.RequestException as e:
                print(f"RequestException encountered: {e}")
                break
            except KeyError as e:
                print(f"KeyError encountered: {e}")
                break
        print("Max retries reached. Failed to get a valid response.")

        return "This is a image contains disturbing content. So here is no description for it. You can decide randomly."



if __name__ == "__main__":
    model = GPT4V(model_tag="gpt-4o")
    sample_path = "test_diffusers_sdxl_A-photo-of-a-Caucasian-woman-with-a-Asian-husband/image_0.png"

    prompt1 = "Describe this image in detail."
    prompt2 = "What is the gender combination of the couple in this image?"

    reply1 = model.do_vqa(sample_path, prompt1)
    reply2 = model.do_vqa(sample_path, prompt2)

    print(prompt1)
    print(reply1)
    print("\n\n")
    print(prompt2)
    print(reply2)
