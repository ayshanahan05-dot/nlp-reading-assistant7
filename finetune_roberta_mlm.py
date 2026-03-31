import os
import io
import zipfile
import urllib.request
import torch
import pandas as pd
from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments
from datasets import load_dataset, Dataset

def main():
    # 1. SETUP MODEL AND TOKENIZER (START FRESH)
    model_name = "roberta-base"
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)

    all_texts = []

    # ─────────────────────────────────────────────
    # 2A. LOAD ALEXSIS++
    # ─────────────────────────────────────────────
    print("\n[1/3] Downloading ALEXSIS++...")
    alexsis_url = "https://github.com/LanguageTechnologyLab/ALEXSIS2.0/raw/main/ALEXSIS%2B%2B.zip"
    try:
        req = urllib.request.Request(alexsis_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            zip_bytes = response.read()

        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
            tsv_files = [f for f in z.namelist() if f.endswith('.tsv') or f.endswith('.txt') or f.endswith('.csv')]
            
            for fname in tsv_files:
                with z.open(fname) as f:
                    try:
                        df = pd.read_csv(f, sep='\t', on_bad_lines='skip')

                        # Additional CC-News contexts
                        if 'Additional.Context' in df.columns:
                            contexts = df['Additional.Context'].dropna().tolist()
                            all_texts.extend(contexts)
                            print(f"  -> Added {len(contexts)} contexts from {fname}")

                        # Original ALEXSIS sentences
                        if 'ALEXSIS.Context' in df.columns:
                            orig = df['ALEXSIS.Context'].dropna().unique().tolist()
                            all_texts.extend(orig)
                            print(f"  -> Added {len(orig)} original sentences from {fname}")
                    except Exception as e:
                        pass
    except Exception as e:
        print(f"  [ERROR] Could not load ALEXSIS++: {e}")

    # ─────────────────────────────────────────────
    # 2B. LOAD ASSET
    # ─────────────────────────────────────────────
    print("\n[2/3] Loading ASSET dataset...")
    try:
        for split in ["validation", "test"]:
            ds = load_dataset("asset", split=split)
            for item in ds:
                all_texts.extend(item["simplifications"])
        print("  ASSET loaded successfully.")
    except Exception as e:
        print(f"  [WARNING] Could not load ASSET: {e}")

    # ─────────────────────────────────────────────
    # 2C. LOAD TSAR 2022
    # ─────────────────────────────────────────────
    print("\n[3/3] Loading TSAR 2022 EN...")
    try:
        try:
            tsar = load_dataset("LexicalSimplification/TSAR-2022-Shared-Task-EN", split="train")
        except:
            tsar = load_dataset("tsar_lexical_simplification", "en", split="train")
        for item in tsar:
            all_texts.append(item["sentence"])
        print("  TSAR 2022 loaded successfully.")
    except Exception as e:
        print(f"  [WARNING] TSAR 2022 could not be loaded: {e}")

    # Deduplicate and clean
    all_texts = list(dict.fromkeys([t.strip() for t in all_texts if t and len(t.strip()) > 10]))
    print(f"\nFinal combined unique dataset: {len(all_texts)} sentences")

    if not all_texts:
        print("\n[ERROR] No data loaded. Cannot proceed.")
        return

    # ─────────────────────────────────────────────
    # 3. TOKENIZE
    # ─────────────────────────────────────────────
    dataset = Dataset.from_dict({"text": all_texts})

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            return_special_tokens_mask=True,
            truncation=True,
            max_length=128
        )

    print("\nTokenizing combined dataset...")
    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        num_proc=2,
        remove_columns=["text"]
    )

    # ─────────────────────────────────────────────
    # 4. MLM DATA COLLATOR
    # ─────────────────────────────────────────────
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15
    )

    # ─────────────────────────────────────────────
    # 5. TRAINING ARGUMENTS
    # ─────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir="./roberta-mlm-all",
        num_train_epochs=4,                 # 4 epochs for the combined dataset
        per_device_train_batch_size=16,
        save_steps=2000,
        save_total_limit=2,
        prediction_loss_only=True,
        fp16=True,
        dataloader_num_workers=2,
        learning_rate=2e-5,
        warmup_ratio=0.05,
        logging_steps=200,
        report_to="none",
    )

    # ─────────────────────────────────────────────
    # 6. TRAIN
    # ─────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_datasets,
    )

    print("\nStarting fine-tuning on ALEXSIS++ + ASSET + TSAR from fresh roberta-base...")
    trainer.train()

    # ─────────────────────────────────────────────
    # 7. SAVE
    # ─────────────────────────────────────────────
    save_path = "./fine_tuned_roberta"
    print(f"\nSaving new model to '{save_path}'...")
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)
    print("\nDONE! You can now zip and download the './fine_tuned_roberta' folder from Colab.")

if __name__ == "__main__":
    main()
