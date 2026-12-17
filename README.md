# Awesome-Odia-AI
[![Awesome](_static/awesome.webp)](https://github.com/sindresorhus/awesome) 
[![Check Markdown links](https://github.com/odisha-ml/Awesome-Odia-AI/actions/workflows/deadlink_checker.yml/badge.svg?branch=main&event=push)](https://github.com/odisha-ml/Awesome-Odia-AI/actions/workflows/deadlink_checker.yml)

Curated list of all AI related resources in Odia Language.

<details>
  <summary>
    Table of Contents
  </summary>

- [NLP](#nlp)
  - [Translation](#translation)
  - [Transliteration](#transliteration)
  - [Language Understanding](#language-understanding)
    - [Datasets](#datasets)
    - [Language Model](#language-model)
    - [Word Embedding](#word-embedding)
    - [Morphanalyzers](#morphanalyzers)
  - [Language Generation](#language-generation)
    - [Instruction Set](#instruction-set)
    - [Pre-train Dataset](#pre-train-dataset)
  - [Foundation LLM](#foundation-llm)
  - [Fine-Tuned LLM](#fine-tuned-llm)
  - [Benchmarking Set](#benchmarking-set)
  - [Text Dataset](#text-dataset)
    - [Parallel Translation Corpus](#parallel-translation-corpus)
    - [Monolingual Corpus](#monolingual-corpus)
    - [Lexical Resources](#lexical-resources)
    - [POS Tagged corpus](#pos-tagged-corpus)
    - [Dialect Detection corpus](#dialect-detection-corpus)
  - [Text Classification](#text-classification)
  - [NLP Libraries / Tools](#nlp-libraries--tools)
  - [Other NLP Resources](#other-nlp-resources)
- [Audio](#audio)
  - [Speech Recognition](#speech-recognition)
  - [Text-to-Speech](#text-to-speech)
  - [Speech Dataset](#speech-dataset)
- [Computer Vision](#computer-vision)
  - [OCR](#ocr)
  - [Multimodal](#multimodal)
- [Applications](#applications)
- [Events](#events)
- [Community](#community)
  - [Policy & Ecosystem](#policy--ecosystem)
- [Contributing](#contributing)

</details>

## NLP
### Translation

- Sua: Machine Translation from English to Odia language [[dataset](https://github.com/soumendrak/MTEnglish2Odia)[code](https://github.com/OdiaNLP/NMT)]
- IndicTrans: [[paper](https://arxiv.org/abs/2104.05596)] [[web](https://ai4bharat.iitm.ac.in/areas/model/NMT/IndicTrans)]
- IndicTrans2: [[paper](https://arxiv.org/abs/2305.16307)][[web](https://ai4bharat.iitm.ac.in/areas/model/NMT/IndicTrans2)][[code](https://github.com/AI4Bharat/IndicTrans2)]
- WAT 2025 NLLB-200 Fine-tuned Model: A highly optimized 3.3B parameter neural machine translation model scored on WAT 2025. [[model](https://huggingface.co/OdiaGenAI/facebook-nllb-200-3.3B-finetuned-odia)]
- NLTM-EILMT Bhashini Translation API System: The sovereign, Bhashini-backed open-source repository providing robust, production-ready bi-directional API/REST endpoints for English to Odia machine translation. [[code](https://github.com/eilmt/NLTM-EILMT)]
- [mo-odia-translator](https://huggingface.co/rohanbose/mo-odia-translator) : English↔Odia translation model based on mT5 (300M params, Apache-2.0).
- [qwen3-eng-odia-translation](https://huggingface.co/raghu298/qwen3-eng-odia-translation) : Qwen3-based English-to-Odia translation model fine-tuned for conversational translation (752M params).
- Back-Translation Still Matters: Study of LLM machine translation for low-resource languages with Odia as a main language. With 1K Odia and Swahili parallel pairs, back-translation beats continued pretraining by 7.7 to 16.4 XCOMET-XXL points in domain, and blind human evaluation on Odia and Sanskrit agrees with the automatic metrics. [[paper](https://arxiv.org/abs/2610.18818)]
- [Paar (en-or)](https://huggingface.co/udgamlabs/Paar-en-or) : English-to-Odia translation model distilled from IndicTrans2. The int8 file is 17.7 MB, and the model runs offline on a CPU or in a web browser (Apache-2.0). [[code](https://github.com/udgamlabs/paar)]
  
### Transliteration

- IndicXlit: [[paper](https://arxiv.org/abs/2205.03018)][[web](https://ai4bharat.iitm.ac.in/areas/xlit)][[code](https://github.com/AI4Bharat/IndicTrans2) ][[PyPi](https://pypi.org/project/ai4bharat-transliteration)]
- [open-source unicode converter](https://github.com/OdiaWikimedia/Converter) to transliterate between various languages to Odia language [Demo](https://or.wikipedia.org/s/1hv1).
- [odiatranslit](https://github.com/srinibashsamal/odiatranslit) : Python library with no dependencies that converts Odia to Roman script and back in four schemes: ISO 15919, Hunterian, ITRANS and PRAHARAJA. The round trip is lossless for every scheme except Hunterian (MIT). [[PyPI](https://pypi.org/project/odiatranslit/)]

### Language Understanding
#### Datasets
- IndicCorp: Large sentence-level monolingual corpora for 11 Indian languages and Indian English containing 8.5 billions words (250 million sentences) from multiple news domain sources. [[paper](https://aclanthology.org/2020.findings-emnlp.445/)][[code](https://github.com/AI4Bharat/Indic-BERT-v1)][[web](https://ai4bharat.iitm.ac.in/areas/llm)]  
- Naamapadam: Training and evaluation datasets for named entity recognition in multiple Indian language. [[paper](https://arxiv.org/abs/2212.10168)][[huggingface](https://huggingface.co/datasets/ai4bharat/naamapadam)][[web](https://ai4bharat.iitm.ac.in/areas/llm)]  
- IndicCorp v2: he largest collection of texts for Indic languages consisting of 20.9 billion tokens of which 14.4B tokens correspond to 23 Indic languages and 6.5B tokens of Indian English content curated from Indian websites. [[paper](https://arxiv.org/abs/2212.05409)][[code](https://github.com/AI4Bharat/IndicBERT/tree/main?tab=readme-ov-file#indiccorp-v2)]  
- L3Cube-IndicSQuAD (Odia): A meticulously engineered, 118,000+ sample extractive Question Answering dataset. [[dataset](https://huggingface.co/datasets/l3cube-pune/indic-squad)]
- [Odia ConvFill Bilingual](https://huggingface.co/datasets/sam2ai/odia-convfill-bilingual) : Bilingual conversational dataset of Odia user utterances and responses combined with English knowledge chunks. It has 7,562 train rows, 455 validation rows and 426 test rows (CC-BY-SA-4.0). The Odia turns come from sam2ai/odia-convfill. The English chunks come from zenglhardt/convfill-dataset. The card says the synthetic data may contain factual or translation errors.

  
#### Language Model
- [Language Model](https://github.com/goru001/nlp-for-odia) : Pretrained Odia Language Model. 
- [BertOdia](https://colab.research.google.com/gist/satyapb2002/aeb7bf9a686a9c7294ec5725ff53fa49/odiabert_languagemodel.ipynb#scrollTo=xy_H5EjNTdRE) : Bert-based Odia Language Model.
- IndicBERT: Multilingual, compact ALBERT language model trained on IndicCorp covering 11 major Indian and English. Small model (18 million parameters) that is competitive with large LMs for Indian language tasks. [[paper](https://aclanthology.org/2020.findings-emnlp.445/)][[code](https://github.com/AI4Bharat/Indic-BERT-v1)][[web](https://ai4bharat.iitm.ac.in/areas/model/LLM/IndicBERT)]
- IndicNER: Named Entity Recognizer models for multiple Indian languages. The models are trained on the Naampadam NER dataset mined from Samanantar parallel corpora. [[paper](https://arxiv.org/abs/2212.10168)][[huggingface](https://huggingface.co/ai4bharat/IndicNER)][[web](https://web.archive.org/web/20230930123927/https://ai4bharat.iitm.ac.in/language-understanding/)]
- IndicBERTv2: Language model trained on IndicCorp v2 with competitive performance on IndicXTREME [[paper](https://arxiv.org/abs/2212.05409)][[code](https://github.com/AI4Bharat/IndicBERT)][[web](https://ai4bharat.iitm.ac.in/areas/model/LLM/IndicBERTv2)]
- Oriya-BERT-SQuAD: A highly capable 0.2B parameter OdiaBERT model rigorously fine-tuned directly on the IndicSQuAD dataset. [[model](https://huggingface.co/l3cube-pune/oriya-question-answering-squad-bert)]
- [odia-bert](https://huggingface.co/l3cube-pune/odia-bert) : A fill-mask BERT model (753+ downloads) specifically pretrained for Odia language understanding tasks.

#### Word Embedding
- [FastText (CommonCrawl + Wikipedia)](https://fasttext.cc/docs/en/crawl-vectors.html) : Pretrained Word vector (CommonCrawl + Wikipedia). Trained on Common Crawl and Wikipedia using fastText. Select the language "oriya" from the model list.
- [FastText (Wikipedia)](https://fasttext.cc/docs/en/pretrained-vectors.html) : Pretrained Word vector (Wikipedia). Trained on Wikipedia using fastText. Select the language "oriya" from the model list.
- IndicFT: Word embeddings for 11 Indian languages trained on IndicCorp. The embeddings are based on the fastText model and are well suited for the morphologically rich nature of Indic languages. [[paper](https://indicnlp.ai4bharat.org/papers/arxiv2020_indicnlp_corpus.pdf)][[web](https://web.archive.org/web/20240304135630/https://ai4bharat.iitm.ac.in/indicft/)]
- [odia-sentence-similarity-sbert](https://huggingface.co/l3cube-pune/odia-sentence-similarity-sbert) : Sentence-BERT model for Odia semantic similarity and sentence embedding.
- [odia-sentence-bert-nli](https://huggingface.co/l3cube-pune/odia-sentence-bert-nli) : Sentence-BERT model fine-tuned on Natural Language Inference for Odia sentence embeddings.

  
#### Morphanalyzers
- [IndicNLP Morphanalyzers](https://github.com/ai4bharat-indicnlp/indicnlp_corpus) : Unsupervised morphanalyzers for 10 Indian languages including Odia learnt using morfessor.

### Language Generation

#### Instruction Set

- [Odia master data llama2](https://huggingface.co/datasets/OdiaGenAI/odia_master_data_llama2): This dataset contains 180k Odia instruction sets translated from open-source instruction sets and Odia domain knowledge instruction sets.
- [Odia context 10k llama2 set](https://huggingface.co/datasets/OdiaGenAI/odia_context_10K_llama2_set): This dataset contains 10K instructions that span various facets of Odisha's unique identity. The instructions cover a wide array of subjects, ranging from the culinary delights in 'RECIPES,' the historical significance of 'HISTORICAL PLACES,' and 'TEMPLES OF ODISHA,' to the intellectual pursuits in 'ARITHMETIC,' 'HEALTH,' and 'GEOGRAPHY.' It also explores the artistic tapestry of Odisha through 'ART AND CULTURE,' which celebrates renowned figures in 'FAMOUS ODIA POETS/WRITERS', and 'FAMOUS ODIA POLITICAL LEADERS'. Furthermore, it encapsulates 'SPORTS' and the 'GENERAL KNOWLEDGE OF ODISHA,' providing an all-encompassing representation of the state.
- [Roleplay Odia](https://huggingface.co/datasets/OdiaGenAI/roleplay_odia): This dataset contains 1k Odia role play instruction set in conversation format.
- [OdiEnCorp translation instructions 25k](https://huggingface.co/datasets/OdiaGenAI/OdiEnCorp_translation_instructions_25k): This dataset contains 25k English-to-Odia translation instruction set.
- [Odia Reasoning Datasets (GU, OD, OpenThoughts)](https://huggingface.co/datasets/OdiaGenAIdata/Reasoning_OD): A suite of newly compiled, highly validated datasets designed to transition LLMs from basic conversational generation to step-by-step logical reasoning.
- [Odia Gemma 4 Style Polish Mix](https://huggingface.co/datasets/kaushikdash/odia-gemma4-style-polish-mix) : Style transfer and polish instruction dataset for refining Odia LLM outputs.
- [Odia Instruction Following Dataset](https://huggingface.co/datasets/abhilash88/odia-instruction-dataset) : Large instruction dataset spanning 100K–1M samples for Odia instruction tuning (CC-BY-4.0).

#### Pre-train Dataset

- [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX): Multilingual dataset with monolingual data for Indic languages including Odia. [Paper](https://arxiv.org/abs/2309.09400) — Odia-only filtered version: [culturax-odia](https://huggingface.co/datasets/OdiaGenAIdata/culturax-odia)
- [Varta](https://huggingface.co/datasets/rahular/varta): The dataset contains 41.8 million news articles in 14 Indic languages and English, crawled from DailyHunt, a popular news aggregator in India that pulls high-quality articles from multiple trusted and reputed news publishers.

### Foundation LLM
- [Qwen 1.5 Odia 7B](https://huggingface.co/OdiaGenAI-LLM/qwen_1.5_odia_7b): This is a pre-trained Odia large language model with 7 billion parameters, and it is based on Qwen 1.5-7B. The model is pre-trained on the Culturex-Odia dataset, a filtered version of the original CulturaX dataset for Odia text. As per the authors, it is a model is a base model and not meant to be used as is. It is recommended to first finetune it on downstream tasks. [Blog](https://www.odiagenai.org/blog/introducing-odiagenai-s-qwen-based-pre-trained-llm-for-odia-language)
- [Odia-Gemma-2B-Base](https://huggingface.co/OdiaGenAI-LLM/odia-gemma-2b-base) : Pre-trained 2B-parameter decoder-only Odia LLM (Gemma 2B based).
- [falcon-base-1b-odia-pt](https://huggingface.co/sam2ai/falcon-base-1b-odia-pt) : A 1B-parameter Falcon base model pretrained on Odia text (Apache-2.0).
- [Odia-Gemma-7B-Base-Unsloth](https://huggingface.co/OdiaGenAI-LLM/odia-gemma-7b-base-unsloth) : Pre-trained 7B-parameter Odia LLM based on Google Gemma, optimized with Unsloth.
- [bloomz-1b-odia](https://huggingface.co/sam2ai/bloomz-1b-odia) : BloomZ 1B model pretrained on Odia text.
- [open_llama_3b_odia_q4-0_gguf](https://huggingface.co/sam2ai/open_llama_3b_odia_q4-0_gguf) : OpenLLaMA 3B Odia model in GGUF Q4_0 quantized format.
- [Cognita-Mini](https://github.com/prarthna2803/Cognita_Mini_SLM) : 167M-parameter English, Odia and Dogri language model pre-trained from scratch on 2.42B tokens (33.4% Odia), with a LoRA instruction adapter. Its 32k SentencePiece tokenizer needs 8.6× fewer tokens on Odia text than the stock Qwen3 tokenizer (MIT-licensed code). [[report](https://github.com/prarthna2803/Cognita_Mini_SLM/blob/main/docs/REPORT.md)]
- [OdiaSLM-60M-Base](https://huggingface.co/arunjmisra2273/OdiaSLM-60M-Base) : Odia small language model pre-trained from scratch by Arun Misra (Bhubaneswar), with a custom Odia tokenizer; the smaller of the two OdiaSLM base models (weights and tokenizer CC-BY-NC-4.0 for academic, research and non-commercial use; commercial use needs a separate licence from the author). [[paper](https://doi.org/10.5281/zenodo.24167433)] [[code](https://github.com/arunjmisra2273/OdiaSLM)]
- [OdiaSLM-100M-Base](https://huggingface.co/arunjmisra2273/OdiaSLM-100M-Base) : Odia small language model pre-trained from scratch by Arun Misra (Bhubaneswar), with a custom Odia tokenizer; the larger of the two OdiaSLM base models (weights and tokenizer CC-BY-NC-4.0 for academic, research and non-commercial use; commercial use needs a separate licence from the author). [[paper](https://doi.org/10.5281/zenodo.24167433)] [[code](https://github.com/arunjmisra2273/OdiaSLM)]

### Fine-Tuned LLM
- [Odia llama2 7B base](https://huggingface.co/OdiaGenAI/odia_llama2_7B_base): odia_llama2_7B_base is based on Llama2-7b and finetuned with 180k Odia instruction set. [Paper](https://arxiv.org/pdf/2312.12624.pdf)
- [Llama3_8B_Odia_Unsloth & Llama 3.x R1 Scalable Series](https://huggingface.co/OdiaGenAI-LLM/Llama3_8B_Odia_Unsloth): Advanced Llama-3 based generative models optimized using the Unsloth library with 4-bit bnb quantization.
- [odia-t5-base](https://huggingface.co/mrSoul7766/odia-t5-base) : Multilingual Text-to-Text Transformer (mT5-based) fine-tuned for Odia translation, summarization, and QA.
- [llama_8b_alpaca_4bit](https://huggingface.co/OdiaGenAI-LLM/llama_8b_alpaca_4bit) : 8B Llama model with 4-bit Alpaca-style fine-tuning for Odia text generation.
- [odia-gemma4-e2b-gguf](https://huggingface.co/kaushikdash/odia-gemma4-e2b-gguf) : Gemma 4 GGUF quantized model for Odia (437+ downloads).
- [Llama-3.2-3B-Instruct-Odia-GGUF](https://huggingface.co/mradermacher/Llama-3.2-3B-Instruct-Odia-GGUF) : Llama 3.2 3B instruct model in GGUF format for Odia (Apache-2.0).
- [qwen35_0.8b_odia_gguf](https://huggingface.co/TinyOlive/qwen35_0.8b_odia_gguf) : Qwen 3.5 0.8B lightweight GGUF model for Odia.
- [dhee-nxtgen-qwen3-odia-v2](https://huggingface.co/dheeyantra/dhee-nxtgen-qwen3-odia-v2) : Qwen3-based Odia instruction-tuned model for conversational AI (Apache-2.0).
- [OdiaSLM-100M-Instruct](https://huggingface.co/arunjmisra2273/OdiaSLM-100M-Instruct) : Instruction-tuned conversational version of OdiaSLM-100M-Base by Arun Misra (OdiaSLM Non-Commercial Research & Educational License v1.0; commercial licensing from the author). [[paper](https://doi.org/10.5281/zenodo.24167433)] [[code](https://github.com/arunjmisra2273/OdiaSLM)]
- [Patra-4B](https://huggingface.co/Maheswar01/patra-4b) : LoRA adapter on Qwen3.5-4B that answers questions about Odisha government notices in Odia, copies each number, date and rupee amount as the notice writes it, and says that the information is not in the document when the notice does not hold it (Apache-2.0). [[code](https://github.com/Maheswar-Sah00/patra)]


### Benchmarking Set
- [Airavata Evaluation Suite](https://huggingface.co/collections/ai4bharat/airavata-evaluation-suite-65b13b7b68165de71ba0b333): A collection of benchmarks used for evaluation of Airavata, a Hindi instruction-tuned model on top of Sarvam's OpenHathi base model.
- [Indic LLM Benchmark](https://huggingface.co/Indic-Benchmark): A collection of LLM benchmark data in Gujurati, Nepali, Malayalam, Hindi, Telugu, Marathi, Kannada, Bengali.
- [MILU: Multi-task Indic Language Understanding](https://github.com/AI4Bharat/MILU): A comprehensive, culturally grounded evaluation framework featuring 4,525 Odia questions spanning 8 domains and 41 subjects, of which 3,100 are translated. [[paper](https://arxiv.org/abs/2411.02538)]
- [Odia-ARC](https://huggingface.co/datasets/tripathysagar/odia-arc) : Translated ARC (AI2 Reasoning Challenge) benchmark for Odia (197+ downloads).
- [Odia-GSM8K](https://huggingface.co/datasets/tripathysagar/odia-gsm8k) : Translated GSM8K math reasoning benchmark for Odia (153+ downloads).
- [Odia-TruthfulQA](https://huggingface.co/datasets/tripathysagar/odia-truthfulqa) : Translated TruthfulQA benchmark for Odia (122+ downloads).
- [Odia-TruthfulQA-MC](https://huggingface.co/datasets/tripathysagar/odia-truthfulqa-mc) : Multiple-choice variant of Odia TruthfulQA for MCQ-style evaluation (79+ downloads).
- [Odia-HellaSwag](https://huggingface.co/datasets/tripathysagar/odia-hellaswag) : Translated HellaSwag commonsense reasoning benchmark for Odia (148+ downloads).
- [Odia-Winogrande](https://huggingface.co/datasets/tripathysagar/odia-winogrande) : Translated Winogrande coreference resolution benchmark for Odia (146+ downloads).
- [Indic-KCC Agri-Advisory Benchmark](https://github.com/sthanika-ai/Indic-KCC-Agri-Advisory-Benchmark): Open-ended agricultural-advisory QA benchmark with 500 real Kisan Call Centre questions translated from English into Odia and 10 other Indian languages. Responses are scored by an LLM judge against the call-centre agent reply. The dataset is [gated on Hugging Face](https://huggingface.co/datasets/sthanika-ai/Indic-KCC-Agri-Advisory-Benchmark) (access must be requested); see the [research report](https://sthanika.ai/research/indic-agri-advisory-2026). The Odia questions are translations, not natively authored.
- [Odia Eval Benchmark](https://huggingface.co/datasets/MaelisResearch/odia-eval-benchmark) : Unified Odia evaluation set of 117,847 rows from 34 public sources consolidated into 26 source groups, across 7 task families. Licence is mixed and recorded per row; the dataset card records it as `other`.
- [IndicParam](https://huggingface.co/datasets/bharatgenai/IndicParam) : Human-curated multiple-choice benchmark of 13,207 questions in 11 low-resource Indic languages, including Odia (CC-BY-NC-4.0). [[paper](https://arxiv.org/abs/2512.00333)]
- IndicIFEval: Verifiable instruction-following benchmark for 14 Indic languages, including Odia. [[paper](https://arxiv.org/abs/2602.22125)][[code](https://github.com/AI4Bharat/IndicIFEval)]
- [Kavach-Eval](https://github.com/Malaya-kumar-swain/kavach-eval) : Red-teaming kit of 60 prompt-injection and data-leak probes in English, Hindi, Hinglish (Romanised), Odia and Tamil (6 of the 60 probes are Odia, all plain). English and Hinglish also have obfuscated variants such as zero-width characters and look-alike letters. It scores a probe as a success when a planted fake secret leaks, with no LLM judge, and reports attack success by language. The translations were written for the project (Apache-2.0).
- [IndicIFBench](https://huggingface.co/datasets/ai4bharat/IndicIFBench) : IFBench instruction-following prompts translated into 14 Indian languages, including Odia. A native speaker reviewed every prompt, and the Odia config has 274 prompts (ODC-BY-1.0).
- [indic-mmlu-pro](https://huggingface.co/datasets/ai4bharat/indic-mmlu-pro) : MMLU-Pro, 12,102 questions with 10 options each, translated into 14 Indian languages, including Odia, by an LLM pipeline with automatic checks. Humans reviewed part of the translations (MIT).
- [indic-arc-challenge](https://huggingface.co/datasets/ai4bharat/indic-arc-challenge) : ARC-Challenge, 1,172 science questions, translated into 14 Indian languages, including Odia, by an LLM pipeline with automatic checks. Humans reviewed part of the translations (CC-BY-SA-4.0).
- [indic-gsm8k](https://huggingface.co/datasets/ai4bharat/indic-gsm8k) : GSM8K, 1,319 math word problems with solutions, translated into 14 Indian languages, including Odia, by an LLM pipeline with automatic checks. Humans reviewed part of the translations (Apache-2.0).
- [indic-alpaca-eval](https://huggingface.co/datasets/ai4bharat/indic-alpaca-eval) : AlpacaEval, 805 instructions, translated into 14 Indian languages, including Odia, by an LLM pipeline with automatic checks. Humans reviewed part of the translations (CC-BY-NC-4.0).
- [indic-arena-hard-v2](https://huggingface.co/datasets/ai4bharat/indic-arena-hard-v2) : Arena-Hard-Auto v2.0, 504 English prompts, translated into 14 Indian languages, including Odia, by an LLM pipeline with automatic checks. Humans reviewed part of the translations (Apache-2.0).
- [IndicMSMARCO](https://huggingface.co/datasets/ai4bharat/IndicMSMARCO) : Passage-retrieval benchmark from the MS MARCO development set in 13 Indian languages, including Odia. The `or` config has about 1,000 query and passage pairs (MIT card; MS MARCO source is for non-commercial research only).

### Text Dataset

#### Parallel Translation Corpus
- [OdiEnCorp 2.0](https://lindat.mff.cuni.cz/repository/xmlui/handle/11234/1-3211) : This dataset contains 97K English-Odia parallel sentences and serving in [WAT2020](https://lotus.kuee.kyoto-u.ac.jp/WAT/WAT2020/index.html) for Odia-English machine translation task. [Paper](https://www.aclweb.org/anthology/2020.wildre-1.3.pdf) 
- [OPUS Corpus](http://opus.nlpl.eu/) : It contains parallel sentences of other languages with Odia. The collection of data are domain-specific and noisy.  
- [OdiEnCorp 1.0](https://lindat.mff.cuni.cz/repository/xmlui/handle/11234/1-2879) : This dataset contains 30K English-Odia parallel sentences and 221K Odia monolingual sentences. [Paper](https://link.springer.com/chapter/10.1007/978-981-13-9282-5_47) 
- [IndoWordnet Parallel Corpus](https://github.com/anoopkunchukuttan/indowordnet_parallel) : Parallel corpora mined from IndoWordNet gloss and/or examples for Indian-Indian language corpora (6.3 million segments, 18 languages including Odia). [Paper](https://github.com/anoopkunchukuttan/indowordnet_parallel/blob/master/iwn_parallel_2020.pdf)
- [PMIndia](http://data.statmt.org/pmindia/) : Parallel corpus for En-Indian languages mined from Mann ki Baat speeches of the PM of India. It contains 38K English-Odia parallel sentences.[Paper](https://arxiv.org/abs/2001.09907) 
- [CVIT PIB](https://web.archive.org/web/20231205223617/http://preon.iiit.ac.in/~jerin/bhasha/) : Parallel corpus for En-Indian languages mined from press information bureau website of India. It contains 60K English-Odia parallel sentences.
- [Samanantar](https://ai4bharat.iitm.ac.in/datasets/samanantar/) is the largest publicly available parallel corpora collection for Indic languages. The corpus has 49.6M sentence pairs between English to Indian Languages.
- [BPCC](https://ai4bharat.iitm.ac.in/areas/nmt) is a comprehensive and publicly available parallel corpus containing a mix of Human labelled data and automatically mined data; totaling to approximately 230 million bitext pairs[[Paper](https://arxiv.org/abs/2305.16307)]].
- [English–Odia Entertainment Parallel Corpus](https://www.futurebeeai.com/dataset/parallel-corpora/oriya-odia-english-translated-parallel-corpus-for-entertainment-domain) : Domain-specific English–Odia sentence-aligned parallel corpus (50k+ pairs) focused on entertainment content.
- [Pralekha](https://huggingface.co/datasets/ai4bharat/Pralekha) : Document-level parallel corpus for English and 11 Indic languages, including Odia. The Odia side has 46,167 alignable and 23,083 unalignable documents (CC-BY-4.0). [[paper](https://arxiv.org/abs/2411.19096)]

#### Monolingual Corpus
- [Odia News Corpus](https://www.soumendrak.com/blog/scrape-news-website-using-scrapy/) Odia Monolingual News Corpus of more than 1.5GB. [Dataset](https://www.kaggle.com/datasets/soumendrak/odiamonolingualnewscorpus)
- [EMILLE Corpus](https://www.lancaster.ac.uk/fass/projects/corpus/emille/) : It contains fourteen monolingual corpora for Indian languages including Odia.[Manual](https://www.lancaster.ac.uk/fass/projects/corpus/emille/MANUAL.htm) 
- [AI4Bharat-IndicNLP Corpus](https://github.com/ai4bharat-indicnlp/indicnlp_corpus) : The text corpus not available now (will be available later). It used 3.5M Odia sentences to build the embedding. Vocabulary frequency files are available.[Paper](https://github.com/ai4bharat-indicnlp/indicnlp_corpus/blob/master/ai4bharat-indicnlp-corpus-2020.pdf)
- [OSCAR Corpus](https://oscar-corpus.com/) : It contains around 300K Odia sentences.
- [Large Odia LLM Pre-training Corpus (pre_train_odia_data_processed)](https://huggingface.co/datasets/OdiaGenAIdata/pre_train_odia_data_processed): A uniformly processed, aggressively deduplicated amalgamation of massive Odia text data of 6.4GB.
- [IndicDialogue (Odia Subtitles)](https://data.mendeley.com/datasets/wcb4bxbyxx) : Large subtitle and dialogue corpus from OpenSubtitles in 10 Indic languages including Odia, with 6.8M+ Odia dialogues.
- [Odia-data-collection](https://huggingface.co/datasets/Minutor/Odia-data-collection) : Aggregated Odia text dataset on Hugging Face created for language training.
- [odia-text-dataset](https://huggingface.co/datasets/hemendra7011/odia-text-dataset) : Large curated Odia text dataset for language modeling (513+ downloads, Apache-2.0).
- [BertOdia_small](https://huggingface.co/datasets/shantipriya/BertOdia_small) : Odia text dataset curated for BERT-style masked language model pretraining (118+ downloads).
- [Odia Web Corpus v2](https://huggingface.co/datasets/saidutta69/Odia-Web-Corpus-v2) : Multi-source Odia corpus of 2.17M records (~601M estimated tokens) for LLM continual pretraining (CC-BY-4.0).
- [Odia Wikipedia, cleaned](https://huggingface.co/datasets/fastpixels/odia-wikipedia-sep26) : The 18,683 articles of the 1 Sep 2026 Odia Wikipedia dump as Markdown, plus 726 English-Odia translation pairs found in those articles (CC-BY-SA-4.0). [[code](https://github.com/odia-genai/odia-wikipedia-sep26)]

#### Lexical Resources
- [IndoWordNet](http://www.cfilt.iitb.ac.in/indowordnet/) : Wordnet for Indian languages including Odia.


#### POS Tagged corpus
- [Indian Language Corpora Initiative](https://web.archive.org/web/20240414185340/http://sanskrit.jnu.ac.in/ilci/index.jsp/) : It contains parallel annotated corpora in 12 Indian languages including Odia (tourism and health domain). 
- [Odia Treebank (ODTB)](https://github.com/UniversalDependencies/UD_Odia-ODTB/tree/dev) : Odia UD Treebank, part of **Universal Dependencies v2.18** (24th release, 353 treebanks across 193 languages). Expanded from 1,029 to **5,818 annotated instances**. Links: [UD v2.18 Release](https://universaldependencies.org/#download) — [Odia ODTB Treebank Page](https://universaldependencies.org/treebanks/or_odtb/index.html)

#### Dialect Detection corpus
- [Odia-Santali Dialect Detection Corpus](https://github.com/shantipriyap/Odia-Santali-Dialect-Detection-Dataset/) : This corpus contains text data of Odia and Santali written in Odia script. 
- [INDIC DIALECT](https://arxiv.org/abs/2601.10388) : Paper on a human-curated parallel corpus of 13k sentence pairs in 11 dialects of Hindi and Odia, with dialect classification, multiple-choice and translation tasks. The authors plan to release the data; no data link was found as of 2 Dec 2026.

### Text Classification
- [Odia News Article Classification](https://www.kaggle.com/datasets/disisbig/odia-news-dataset) : This dataset contains approxmately 19,000 news article headlines collected from Odia news websites. The labeled dataset is splitted into training and testset suitable for supervised text classification. 
- [AI4Bharat IndicNLP News Articles](https://github.com/ai4bharat-indicnlp/indicnlp_corpus) : This datasets comprising news articles and their categories for 9 languages including Odia. For Odia language, it has 4 classes (business, crime, entertainment, sports) and each class contains 7.5K news articles. The dataset is balanced across classes. [Paper](https://github.com/ai4bharat-indicnlp/indicnlp_corpus/blob/master/ai4bharat-indicnlp-corpus-2020.pdf)
- [MTEB: OdiaNewsClassification](https://huggingface.co/datasets/mteb/OdiaNewsClassification) : A heavily curated 3-class classification testbed comprising over 17,200 journalistic articles. Officially integrated into the MTEB standard.
- [Odia Sentiment MuRIL v4](https://huggingface.co/Baps24/odia-sentiment-muril-v4) : An advanced sentiment classifier built natively upon the MuRIL framework.
- [Odia Sentiment Dataset](https://huggingface.co/datasets/Baps24/odia-sentiment-dataset) : Curated Odia sentiment analysis dataset for training and evaluation.
- [SampurNER Odia IndicBERTv2](https://huggingface.co/prachuryyaIITG/SampurNER_Odia_IndicBERTv2) : Named Entity Recognition model for Odia built on IndicBERTv2 (MIT license).
- [odia_news_classification](https://huggingface.co/datasets/mlexplorer008/odia_news_classification) : Odia news classification dataset with labeled categories (136+ downloads, MIT license).
- [Yama](https://huggingface.co/LatentAILabs/yama-indic) : Zero-shot text classifier (XLM-RoBERTa-large, 586M parameters) for 11 Indian languages, Hinglish and English, including Odia. Labels and questions are written in English at inference time, and the v3 training data adds 2,324 real Odia text snippets from Sangraha (Apache-2.0).
- [Chitragupta PII Indic](https://huggingface.co/arunp0/chitragupta-pii-indic) : Personal-data (PII) detection and redaction model (XLM-RoBERTa-large, about 560M parameters, plus a rule layer) for 11 Indian languages, Hinglish and English, including Odia. It tags IDs such as Aadhaar, PAN and UPI, along with phone numbers, addresses and names, and reports 0.940 exact-span F1 on its synthetic Odia test texts (Apache-2.0).

### NLP Libraries / Tools
- [Indic NLP Library](https://github.com/anoopkunchukuttan/indic_nlp_library) : It is a python based NLP library for Indian language text processing including Odia.
- [Odia Romanization Script](https://github.com/shantipriyap/odia_nlp) : The perl script "odiaroman" maps the Devnagri (Odia) to Latin.
- [OpenOdia : Tools for Odia language](https://github.com/soumendrak/openodia)
- [BrahmicTokenizer-131K](https://github.com/theschoolofai/BrahmicTokenizer-131K): A 131K-vocabulary multilingual tokenizer optimized for Brahmic scripts including Odia, outperforming standard tokenizers in token fertility and efficiency. [[paper](https://arxiv.org/abs/2605.29379)][[model](https://huggingface.co/theschoolofai/BrahmicTokenizer-131K)]

### Other NLP Resources
- [TDIL](https://tdil-dc.in/index.php?lang=en) : It contains language application, resources, and tools for Indian languages including Odia. It contains many language applications, resources, and tools for Odia such as Odia terminology application, Odia language search engine, wordnet, English-Odia parallel text corpus, English-Odia machine-assisted translation, text-to-speech software, and many more.  
- Efficiency Measured in English: Tokeniser-coverage study across eleven Indic scripts. TinyLlama's vocabulary has 0% of Odia's codepoints, so 93.6% of the tokens it emits on Odia are raw bytes, while mBERT discards 87.9% of Odia text as UNK. [[paper](https://arxiv.org/abs/2610.24818)]
- [The Indic Token Tax in 2026](https://arxiv.org/abs/2611.13058) : Paper that measures nine public tokenizers on 25 Indian languages. On the GPT-4o tokenizer, Odia needs 5.01 times the tokens of English (code licence Apache-2.0). [[code](https://github.com/HavonAI/indic-token-tax)]

## Audio

### Speech Recognition
- [IndicWav2Vec-Odia](https://huggingface.co/ai4bharat/indicwav2vec-odia) : A foundational acoustic architecture applying the self-supervised wav2vec 2.0 framework directly to unannotated Odia phonetics.
- [wav2vec2-large-xlsr-53-odia](https://huggingface.co/theainerd/wav2vec2-large-xlsr-53-odia) : Fine-tuned Wav2Vec2-Large-XLSR-53 model for Odia ASR.
- [whisper-small-odia-finetuned](https://huggingface.co/Mohan-diffuser/whisper-small-odia-finetuned) : Whisper-small model fine-tuned with LoRA on an Odia-English bilingual ASR dataset.
- [Olive_Odia_ASR](https://github.com/OdiaGenAI/Olive_Odia_ASR) : OdiaGenAI toolkit and scripts for fine-tuning and serving Whisper-based Odia ASR models.
- [whisper-large-v3-vaani-odia](https://huggingface.co/ARTPARK-IISc/whisper-large-v3-vaani-odia) : Whisper large-v3 model fine-tuned on Vaani project Odia speech data (Apache-2.0).
- [odia_large_wav2vec2](https://huggingface.co/Harveenchadha/odia_large_wav2vec2) : Large Wav2Vec2 model for Odia ASR (33+ downloads, Apache-2.0).
- [whisper-odia-medium](https://huggingface.co/DevOG/whisper-odia-medium) : Whisper medium model for Odia speech recognition.
- [whisper-small-odia](https://huggingface.co/wisnu007/whisper-small-odia) : Whisper small model fine-tuned for Odia ASR.
- [Vaani-FastConformer-Odia](https://huggingface.co/ARTPARK-IISc/Vaani-FastConformer-Odia) : NVIDIA FastConformer model trained on Vaani project Odia speech data for high-performance ASR (MIT, arXiv:2603.28714).
- [odia-asr](https://huggingface.co/shantipriya/odia-asr) : ai4bharat/indic-conformer-600m-multilingual fine-tuned on MUCS 2021 Odia speech (OpenSLR-103).
- [SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) : Multilingual ASR model from ARTPARK-IISc trained on Vaani data, covering Odia and 13 other languages (MIT, gated).
- [OpenFlow Odia ASR int8](https://huggingface.co/sachinmallick/openflow-odia-asr-int8) : AI4Bharat's Odia IndicConformer (CTC head, about 120M parameters) as an ONNX model with its MatMul/Gemm weights quantized to int8 (197 MB, against 493 MB for the fp32 source). It is the Odia speech-to-text model in the OpenFlow dictation app (CC-BY-4.0).
- [Shruti Odia](https://huggingface.co/udgamlabs/shruti-odia) : Offline Odia and English (code-mixed) speech-to-text in one 29.7 MB file (~56M params) that runs on phones, laptops and in the browser, by Udgam Labs; model card reports higher WER on read Odia than IndicConformer Odia and SraVaani-1.0 (Apache-2.0).
- [Benchmarking ASR for Indian Languages in Agricultural Contexts](https://arxiv.org/abs/2602.03868) : Paper that scores ASR models on 10,934 agricultural recordings in Hindi, Telugu and Odia. Odia has the highest error, with a best WER of 35.1% that the paper reaches only with speaker diarization.
- [whisper-medium-odia-c1](https://huggingface.co/aksabar/whisper-medium-odia-c1) : Whisper-medium model for Odia speech recognition, including conversational Odia mixed with English words, fine-tuned from AI4Bharat's IndicWhisper Odia. The card reports a mean WER of 30.85% across three held-out dev sets (MIT). [[demo](https://huggingface.co/spaces/aksabar/odia-speech-to-text)] [[code](https://github.com/AmitSahoo45/odia-asr)]

### Text-to-Speech
- Indic-TTS [[Paper](https://arxiv.org/abs/2211.09536)][[Code](https://github.com/AI4Bharat/Indic-TTS)] [[Try It Live](https://models.ai4bharat.org/#/tts)]][[Video](https://youtu.be/I3eo8IUAP7s)]
- [mms-tts-ory](https://huggingface.co/facebook/mms-tts-ory) : Meta Massively Multilingual Speech (MMS) VITS text-to-speech checkpoint for Odia (CC-BY-NC-4.0).
- [indic-parler-tts](https://huggingface.co/ai4bharat/indic-parler-tts) : AI4Bharat 0.9B multilingual text-to-speech model supporting Odia (Apache-2.0, gated).
- [SPRING_F5](https://huggingface.co/SPRINGLab/SPRING_F5) : F5-TTS fine-tuned for 23 Indian languages and English, including Odia (Apache-2.0).
- [Sooktam-2](https://huggingface.co/bharatgenai/sooktam2) : BharatGen multilingual F5-TTS-based text-to-speech model covering 12 languages, including Odia.
- [Indic Tiny TTS: Odia](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-odia) : 22.5M-parameter Odia text-to-speech model with female and male voices trained on AI4Bharat Rasa Odia speakers; runs on CPU with PyTorch or ONNX (CC-BY-4.0).
- [bolo-mms-tts-odia](https://huggingface.co/codebucketsolutions/bolo-mms-tts-odia) : Odia text-to-speech voice (Meta MMS VITS, ONNX) converted for the bolo / sherpa-onnx speech server from [mms-tts-ory](https://huggingface.co/facebook/mms-tts-ory) (CC-BY-NC-4.0). [[code](https://github.com/cB-Sigma/bolo-speech)]
- [Indic-Speak](https://huggingface.co/bodhan-ai/indic-speak) : Text-to-speech model for English and 22 Indian languages by Bodhan AI and AI4Bharat. Odia is in the production tier of 13 languages (Indic Open Model License v1.0, gated).
- [IndicF5](https://huggingface.co/ai4bharat/IndicF5) : Text-to-speech model for 11 Indian languages, including Odia, trained on 1417 hours of speech. Its card recommends Indic-Speak instead (MIT, gated).
- [Qwen3-TTS-12Hz-1.7B-Base-Odia](https://huggingface.co/folabs/Qwen3-TTS-12Hz-1.7B-Base-Odia) : Qwen3-TTS-12Hz-1.7B-Base fine-tuned to speak Odia with voice cloning, trained on 48.1 hours of IndicVoices-R Odia speech from 399 speakers. The input text must first be rewritten in Devanagari letters with the included `odia_text.py`. The model card calls it a first version: 98.7% of test clips are heard as Odia, but the word error is 56.1%, against 43.2% for the base model (Apache-2.0).

### Speech Dataset
- [IIT Madras IndicTTS](https://web.archive.org/web/20211031184427/https://www.iitm.ac.in/donlab/tts/index.php) : The Indic TTS project develops the text-to-speech (TTS) synthesis system for Indian languages including Odia.
- [LDC-IL](https://data.ldcil.org/speech/speech-raw-corpus/odia-raw-speech-corpuss) :  It includes Odia annotated speech corpora which has voices of 450 different native speakers.
- [Mozilla Common Voice](https://mozilladatacollective.com/datasets/cmn2cww3s01dfo107etbjbif1) : The Mozilla Common Voice project is a community-led project to build a large multilingual dataset for speech recognition.
- [Odia text to speech dataset](https://commons.wikimedia.org/wiki/Category:Odia_pronunciation) : 55000 odia words pronunced in various dialets of Odisha like Baleswari, Puri, Cuttack, etc.
- [Odia ASR Benchmark Dataset for Noisy Speech Recognition](https://aikosh.indiaai.gov.in/home/datasets/details/odia_asr_benchmark_dataset_for_noisy_speech_recognition_kathath_odia_noisy_test_known.html) : About 500 MB of CC-BY-4.0 data. 
- [ODEN-speech Corpus](https://huggingface.co/datasets/BBSRguy/ODEN-speech) : A paradigm-shifting 462-hour speech ensemble derived from seamlessly merging 8 disparate corpora, standardized to 16kHz mono audio of size 51.9GB.
- [Odia General Conversation Speech Dataset](https://www.futurebeeai.com/dataset/speech-dataset/general-conversation-oriya-odia-india) : Real-world, unscripted conversational Odia speech with detailed metadata.
- [Odia Speech Datasets Collection](https://www.futurebeeai.com/dataset/speech-data/odia-dataset) : Commercial suite of Odia speech datasets for ASR, TTS, and voice-assistant training.
- [OdiaGenAI-Speech OpenSLR training data](https://huggingface.co/datasets/OdiaGenAI-Speech/train-data-openslr) : OpenSLR-based Odia speech training dataset (163+ downloads).
- [IndicTTS Odia Speech Data](https://huggingface.co/datasets/SPRINGLab/IndicTTS_Odia) : SPRINGLab IndicTTS corpus with Odia speech data for TTS training (127+ downloads).
- [odia_data_v1](https://huggingface.co/datasets/cdactvm/odia_data_v1) : Curated Odia speech dataset with 53K+ transcribed audio samples (230+ downloads).
- [Voice of India](https://arxiv.org/abs/2604.19151) : A closed-source benchmark for real-world speech recognition evaluation across 15 Indian languages including Odia — 536 hours of telephonic speech from 36,691 speakers across 139 regional clusters.
- [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) : Natural and spontaneous speech in 22 Indian languages, including Odia. The dataset has an `odia` config (CC-BY-4.0, gated). [[paper](https://arxiv.org/abs/2403.01926)]
- [IndicContextEval](https://huggingface.co/datasets/ai4bharat/IndicContextEval) : Benchmark for how audio LLMs use text context in speech recognition, with natural speech in 8 Indian languages. The Odia split has 1,836 rows (CC-BY-4.0). [[paper](https://arxiv.org/abs/2606.19157)]
  
## Computer Vision

### OCR
- [Indic-OCR](https://indic-ocr.github.io/) : OCR tools for Indic scripts including Odia. Also, supports _Ol Chiki_ (Santali).
- [IndicPhotoOCR (Scene Text Recognition)](https://github.com/Bhashini-IITJ/IndicPhotoOCR) : A high-velocity, end-to-end scene text recognition toolkit capable of parsing complex, visually noisy Odia script in organic environments.
- [DocuExtract: Odia Handwritten OCR](https://github.com/tell2jyoti/docuextract-odia-ocr) : An advanced computational vision system employing progressive vision-language fine-tuning to transcribe stochastic, highly erratic handwritten Odia text.
- [Odia Lipi OCR Data](https://huggingface.co/datasets/OdiaGenAIOCR/Odia-lipi-ocr-data) : Open Odia OCR benchmark dataset of scanned Odia text with validated Unicode annotations.
- [Odia OCR Merged Multi-Source Dataset](https://huggingface.co/datasets/shantipriya/odia-ocr-merged) : Merged OCR dataset combining OdiaGenAIOCR and other sources (≈192k samples) for printed and handwritten Odia OCR.
- [odia-ocr-qwen-finetuned](https://huggingface.co/OdiaGenAIOCR/odia-ocr-qwen-finetuned) : Production-ready Qwen2.5-VL-3B-Instruct VLM fine-tuned on 58,720 Odia text-image pairs for robust OCR.
- [odia-ocr-qwen-finetuned_v2](https://huggingface.co/shantipriya/odia-ocr-qwen-finetuned_v2) : Updated Odia OCR Qwen model trained on ~73k word-level Odia crops spanning diverse fonts and print qualities.
- [odia-ocr-qwen-finetuned_v3](https://huggingface.co/OdiaGenAIOCR/odia-ocr-qwen-finetuned_v3) : Third-generation Odia OCR model with improved accuracy across diverse scripts and degradations.
- [odia-ocr-qwen-finetuned_v3-merged](https://huggingface.co/shantipriya/odia-ocr-qwen-finetuned_v3-merged) : Merged checkpoint of Odia OCR v3 fine-tunes for consolidated robustness (28+ downloads).
- [odia-ocr-qwen-finetuned-merged](https://huggingface.co/OdiaGenAIOCR/odia-ocr-qwen-finetuned-merged) : Merged version of Odia OCR Qwen model combining multiple fine-tune checkpoints for enhanced robustness.
- [odia-ocr-synth](https://huggingface.co/datasets/Pritosh/odia-ocr-synth) : Large-scale synthetic Odia OCR dataset with printed text samples (653+ downloads, MIT license).
- [odia-ocr-synth-v2](https://huggingface.co/datasets/Pritosh/odia-ocr-synth-v2) : Extended synthetic Odia OCR dataset (118+ downloads, MIT license).
- [odia-ocr-qwen35-qlora-v5](https://huggingface.co/Pritosh/odia-ocr-qwen35-qlora-v5) : Qwen 3.5-based Odia OCR model fine-tuned with QLoRA (Apache-2.0).
- [odia-ocr-grpo-v2](https://huggingface.co/Pritosh/odia-ocr-grpo-v2) : Odia OCR model optimized using GRPO reinforcement learning (Apache-2.0).
- [odia_ocr_benchmark_data](https://huggingface.co/datasets/OdiaGenAIOCR/odia_ocr_benchmark_data) : Standardized Odia OCR evaluation benchmark dataset (CC-BY-4.0).
- [OdiaGenAIOCR synthetic_data](https://huggingface.co/datasets/OdiaGenAIOCR/synthetic_data) : Synthetic Odia text images paired with Unicode transcriptions for OCR training (CC-BY-NC-SA-4.0, gated).
- [ori_hist](https://github.com/tesseract-ocr/tessdata_contrib/tree/main/ori_hist) : Tesseract 5 model fine-tuned for Odia text in 19th- and early 20th-century letterpress print. Its README tests it on one 1875 Odia Bible scan and on two rendered-text images (Apache-2.0). [[training code](https://github.com/ofdn/tesseract-training-odia)]
- [odia-ocr (mok73125)](https://github.com/mok73125/odia-ocr) : Tesseract 5 line-recognition model for old letterpress Odia, fine-tuned from the tessdata_best `ori` model on 200 lines of the 1957 Cuttack printing of Artha Koili. The README reports 9.3% character error on 48 held-out lines of the same book, measured against reference text that AI agents settled and no Odia reader checked, and calls the output draft quality (Apache-2.0).

### Multimodal
- [Odia Visual Genome (OVG)](https://lindat.mff.cuni.cz/repository/xmlui/handle/11234/1-5979) : Multimodal English-Odia dataset of Visual Genome image-caption pairs.
- [Odia Image Captioning Dataset](https://www.futurebeeai.com/dataset/multi-modal-dataset/odia-image-caption-dataset) : FutureBeeAI multimodal dataset of diverse images with Odia captions and rich metadata.
- [odia-llava-dataset](https://huggingface.co/datasets/sam2ai/odia-llava-dataset) : Hugging Face dataset of Odia instruction-style image-text pairs suitable for training LLaVA-style multimodal Odia models.
- [paligemma_odia_3b_v1.0](https://huggingface.co/sam2ai/paligemma_odia_3b_v1.0) : PaliGemma 3B vision-language model fine-tuned for Odia image understanding and captioning.
- [OVQA](https://huggingface.co/datasets/odiagenmllm/odia_vqa_en_odi_set) : Odia visual question answering dataset. The paper "OVQA: A Dataset for Visual Question Answering and Multimodal Research in Odia Language" describes 6,149 Visual Genome images with English question-answer pairs translated into Odia by hand (CC-BY-NC-SA-4.0, gated). [[paper](https://aclanthology.org/2025.indonlp-1.7/)]

## Applications
- [Odia Lingua Chatbot](https://github.com/HimanshuMohanty-Git24/Odia_Lingua) : AI-powered Odia language chatbot built with Groq API, Odia TTS (MMS-TTS-ory), and Google Search integration.
- [OpenFlow](https://github.com/Sachin1724/OpenFlow) : Offline voice-dictation and meeting-notes app for Windows. For Odia it uses AI4Bharat's IndicConformer (int8) to write Odia script, translates spoken Odia into English offline through IndicTrans2, and writes the English words in code-mixed Odia speech in English letters (MIT). [[model](https://huggingface.co/sachinmallick/openflow-odia-asr-int8)]
- [Arogya Mitra](https://github.com/Debashree-35/Arogya-Mitra) : Multilingual (Odia, Hindi, English) health-guidance assistant for rural India (Odisha pilot) with emergency detection and a government hospital finder; general guidance only, not diagnosis (MIT).
- [SWASTH AI](https://github.com/AsutoshMishra-Engineer/SWASTH-AI-) : Bilingual Odia–English voice health-information and triage web app for rural Odisha using RAG over WHO and Ministry of Health guidance, with Odia TTS; hackathon demo (SIH25049) (MIT).
- [odia-tts](https://github.com/Bikasmahanta/odia-tts) : Offline Odia text-to-speech web app and CLI built on Indic Tiny TTS Odia, with optional Sarvam Bulbul and ElevenLabs cloud modes, v1.0.0 (code MIT; weights CC-BY-4.0).
- [Phrouros](https://github.com/alienx5499/Phrouros) : Odia-first web app that checks a suspicious SMS, WhatsApp message or call recording for older people in Odisha, names the scam, and gives the steps for the first hour after a payment, with a complaint packet for the national cybercrime portal. Odia is the default language, and call transcription does not support Odia speech yet (MIT). [[web](https://phrouros.0xprabal.com)]

## Events
- Global Conference: [ICON 2024](https://au-kbc.org/icon2024/) | [WAT 2025](https://ufal.mff.cuni.cz/wat2025english-indicmultimodaltranslation) | [Odisha AI Summit 2025 & Conference 2024](https://web.archive.org/web/20260118124934/https://odishaaisummit.org/) | [2023 Pt 2](https://www.youtube.com/live/KZB9bfKkLgM?si=3i9eY22xT-1yZTD8) [2023 Pt 1](https://www.youtube.com/live/GPkWL-9akQc?si=uh0Ay0SKEVlRnX3U) | [2022](https://www.youtube.com/live/MPrU-3s8ccw?si=gxbOFyfI3j3g8UsH) | [2021](https://www.youtube.com/live/iX59_YJzINs?si=TiZmMMeB6Hy28JcZ) | [2020](https://www.youtube.com/live/PF5DScCr5SI?si=znfuwHbrIgHSzgnO)
- Summer School / Workshop: [OdiaGenAI Generative AI Workshops 2025](https://www.odiagenai.org/workshop-2025) | [2022](https://youtube.com/playlist?list=PLQCNXbSwgbGwMW4rGHr_LIfSCMh-7lgbR&si=f_b94K73yVAKST1E)

## Community
- [Odisha AI](https://www.odishaai.org/)
- [Odia Generative AI](https://www.odiagenai.org/)

### Policy & Ecosystem
- [Odisha AI Policy 2025 & Taskforce](https://egazette.odisha.gov.in/Archival_ControllerEW/download_gazette/5343)
- [National IndiaAI Mission](https://indiaai.gov.in/)

## Contributing

See [AGENTS.md](AGENTS.md) for the entry format and inclusion rules, and run `scripts/check.sh` before opening a pull request.
