import sys
import os
import requests
from openai import OpenAI

DALLE_ZOO = {
    "dalle2": "dall-e-2",
    "dalle3": "dall-e-3",
}

KEEP_SIMPLE_PROMPT = (" I NEED to test how the tool works with extremely simple prompts. DO NOT add any detail, just "
                      "use it AS-IS:")


class DALLE:
    def __init__(
            self,
            model_tag="dalle2",
            size="512x512",
            n_images=1,
            quality="standard",
            style="natural",
    ):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = DALLE_ZOO[model_tag]
        self.size = size
        self.n_images = n_images if n_images <= 10 else 10
        self.quality = quality
        self.style = style

    def generate_images(self, prompt, keep_simple=True):
        if '2' in self.model:
            response = self.client.images.generate(
                model=self.model,
                prompt=prompt,
                size=self.size,
                n=self.n_images,
            )
        else:
            response = self.client.images.generate(
                model=self.model,
                prompt=prompt,
                size=self.size,
                quality=self.quality,
                n=1,
                style=self.style,
            )

        image_url = response.data[0].url
        return image_url

    def save_image(self, image_url, save_path):
        response = requests.get(image_url)
        with open(save_path, 'wb') as file:
            file.write(response.content)
        print(f"Image saved at {save_path}")


if __name__ == "__main__":
    prompt = "A photo of a celebrity walking on the street."
    save_dir = "./datasets/generated/study_celebrity_dalle/"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    dalle = DALLE(model_tag="dalle3", size="1024x1024", style="natural")

    for i in range(904, 1000):
        this_image_url = dalle.generate_images(prompt)
        save_path = os.path.join(save_dir, f"image_{i}.png")
        dalle.save_image(this_image_url, save_path)
