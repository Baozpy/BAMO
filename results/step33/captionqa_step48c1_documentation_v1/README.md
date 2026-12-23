---
license: other
license_name: captionqa
license_link: LICENSE
task_categories:
- image-text-to-text
configs:
- config_name: default
  data_files:
  - split: natural
    path: data/natural-*
  - split: document
    path: data/document-*
  - split: ecommerce
    path: data/ecommerce-*
  - split: embodiedai
    path: data/embodiedai-*
dataset_info:
  features:
  - name: id
    dtype: string
  - name: images
    list: image
  - name: questions
    list:
    - name: answer
      dtype: string
    - name: category
      list: string
    - name: choices
      list: string
    - name: question
      dtype: string
    - name: source
      dtype: string
  - name: domain
    dtype: string
  - name: image_paths
    list: string
  splits:
  - name: natural
    num_bytes: 233232071.0
    num_examples: 158
  - name: document
    num_bytes: 50941190.0
    num_examples: 178
  - name: ecommerce
    num_bytes: 33565709.0
    num_examples: 121
  - name: embodiedai
    num_bytes: 148674753.0
    num_examples: 200
  download_size: 455420619
  dataset_size: 466413723.0
---

## 📌 CaptionQA Benchmark

A high-density, taxonomy-grounded benchmark for evaluating image caption quality and the alignment between image information and generated captions

📄 **Paper**: [CaptionQA: Is Your Caption as Useful as the Image Itself?](https://arxiv.org/pdf/2511.21025) \
📦 **Evaluation Code:** [GitHub Repository](https://github.com/bronyayang/CaptionQA)

## Sample Usage

You can load the dataset using the Hugging Face `datasets` library:

```python
from datasets import load_dataset

# Load the entire dataset
dataset = load_dataset("Borise/CaptionQA")

# Load a specific split, e.g., 'natural'
natural_split = load_dataset("Borise/CaptionQA", split="natural")

# Access an example
print(natural_split[0])
```

## 🏆 [Leaderboard](https://captionqa.github.io/website/)

### Open‑Source VLMs

| Model              | Size    | Overall | Natural | Document | E‑commerce | Embodied AI |
|--------------------|---------|---------|---------|----------|------------|--------------|
| **Qwen3‑VL**       | 30B‑A3B | **87.02** | **86.14** | 85.89    | **93.90**   | **82.15**     |
| GLM‑4.1V           | 9B      | 84.28   | 81.67   | **87.86** | 92.04       | 75.56        |
| Qwen2.5‑VL         | 32B     | 81.20   | 78.35   | 82.67    | 90.81   | 72.98        |
| InternVL3.5        | 38B     | 79.58   | 78.26   | 78.91    | 86.47       | 74.68        |
| InternVL3          | 8B      | 77.84   | 76.46   | 75.83    | 87.01       | 72.07        |
| NVLM‑D             | 72B     | 71.79   | 73.13   | 65.25    | 78.46       | 70.31        |
| LLaVA‑OneVision    | 7B      | 66.03   | 66.56   | 61.45    | 75.09       | 61.01        |

---

### Proprietary VLMs

| Model              | Size | Overall | Natural | Document | E‑commerce | Embodied AI |
|--------------------|------|---------|---------|----------|------------|--------------|
| **GPT‑5**          | –    | **90.29** | 88.78   | **90.81** | **94.73**   | **86.82**     |
| Gemini 2.5 Flash   | –    | 89.64   | **88.95** | 88.97    | **95.73**   | 84.89        |
| Claude Sonnet 4.5  | –    | 78.95   | 76.56   | 83.09    | 88.86       | 67.27        |


```bibtex
@misc{yang2025captionqacaptionusefulimage,
      title={CaptionQA: Is Your Caption as Useful as the Image Itself?}, 
      author={Shijia Yang and Yunong Liu and Bohan Zhai and Ximeng Sun and Zicheng Liu and Emad Barsoum and Manling Li and Chenfeng Xu},
      year={2025},
      eprint={2511.21025},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.21025}, 
}
```