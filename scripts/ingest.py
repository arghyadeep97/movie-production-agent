import os
import uuid
import gc 
from pathlib import Path
import torch

from PIL import Image
import chromadb
import fitz  # PyMuPDF

# Native Hugging Face Transformers Components
from transformers import (
    CLIPProcessor, 
    CLIPModel, 
    Qwen2VLForConditionalGeneration, 
    AutoProcessor
)
from sentence_transformers import SentenceTransformer
# LangChain Markdown Chunking & Embedding Modules
from langchain_text_splitters import MarkdownTextSplitter

# =========================================================
# 1. GLOBAL CONFIGURATIONS
# =========================================================
TECHNICAL_BOOKS_PATH = "../books/technical"
NARRATIVE_BOOKS_PATH = "../books/narrative"
CHROMA_DB_PATH = "../chroma_db"
IMAGE_OUTPUT_DIR = "../extracted_images"

TEXT_COLLECTION_NAME = "hybrid_text_collection"
IMAGE_COLLECTION_NAME = "hybrid_image_collection"

TEXT_MODEL_NAME = "BAAI/bge-large-en-v1.5"             # 1024-dim native text embedding
IMAGE_MODEL_NAME = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K" # 1024-dim native image embedding
VLM_MODEL_NAME = "Qwen/Qwen2-VL-2B-Instruct"           # VRAM-isolated vision encoder

CHUNK_SIZE = 2500
CHUNK_OVERLAP = 400
CHROMA_BATCH_SIZE = 1000 

os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)
text_splitter = MarkdownTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


# =========================================================
# 2. CORE HELPER FUNCTIONS
# =========================================================
def clear_gpu_memory():
    """Forces aggressive RAM and VRAM cleanup to avoid OOM."""
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.ipc_collect()


def extract_pdf_data_smart_pymupdf(pdf_path, book_name):
    """Analyzes PDF structures to extract Markdown text and raw images."""
    print(f"[SMART-PARSE] Analyzing semantic layout structure for: {pdf_path}")
    saved_image_paths = []
    full_markdown_chunks = []
    
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_dict = page.get_text("dict")
            blocks = page_dict.get("blocks", [])
            
            full_markdown_chunks.append(f"\n\n## Page {page_num + 1}\n\n")
            
            for img_idx, block in enumerate(blocks):
                if block["type"] == 0:  # Structural Text Block
                    block_text = []
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if not text: 
                                continue
                            
                            font_size = span["size"]
                            font_flags = span["flags"]
                            is_bold = bool(font_flags & 2)
                            
                            # Heuristics mapping
                            if font_size >= 22 and is_bold:
                                block_text.append(f"\n\n# {text}\n\n")
                            elif 14 <= font_size < 22 and is_bold:
                                block_text.append(f"\n\n## {text}\n\n")
                            elif 11 <= font_size < 14 and is_bold:
                                block_text.append(f"\n\n### {text}\n\n")
                            else:
                                block_text.append(text + " ")
                                
                    if block_text:
                        full_markdown_chunks.append("".join(block_text) + "\n\n")  # Logical paragraph separation
                
                elif block["type"] == 1:  # Core Image Block
                    image_bytes = block["image"]
                    image_ext = block["ext"]
                    if len(image_bytes) < 5120:  # Eliminate noise artifacts smaller than 5KB
                        continue
                    
                    img_name = f"{Path(book_name).stem}_p{page_num + 1}_img{img_idx}_{uuid.uuid4().hex[:8]}.{image_ext}"
                    img_save_path = os.path.join(IMAGE_OUTPUT_DIR, img_name)
                    
                    with open(img_save_path, "wb") as f:
                        f.write(image_bytes)
                        
                    saved_image_paths.append(img_save_path)
                    inline_markdown_tag = f"\n\n![Visual Diagram: {img_name}]({os.path.abspath(img_save_path)})\n\n"
                    full_markdown_chunks.append(inline_markdown_tag)
        doc.close()
    except Exception as e:
        print(f"[ERROR] Smart PyMuPDF Parse failed on {book_name}: {e}")
        
    markdown_content = "".join(full_markdown_chunks).replace("  ", " ").replace("\n\n\n", "\n\n")
    return markdown_content, saved_image_paths


def safe_batch_insert(collection, ids, documents, embeddings, metadatas):
    """Batches uploads to ChromaDB safely."""
    for i in range(0, len(ids), CHROMA_BATCH_SIZE):
        collection.add(
            ids=ids[i:i + CHROMA_BATCH_SIZE],
            documents=documents[i:i + CHROMA_BATCH_SIZE],
            embeddings=embeddings[i:i + CHROMA_BATCH_SIZE],
            metadatas=metadatas[i:i + CHROMA_BATCH_SIZE]
        )


# =========================================================
# 3. SEQUENTIAL HYBRID INGESTION PIPELINE ENGINE
# =========================================================
def process_hybrid_directory_sequentially(directory_path, category):
    pdf_files = list(Path(directory_path).glob("*.pdf"))
    print(f"\n[START] Scanning {len(pdf_files)} textbooks inside folder: {directory_path}")

    # Synchronizing DB Clients with explicit COSINE metric space
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    text_collection = chroma_client.get_or_create_collection(name=TEXT_COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    image_collection = chroma_client.get_or_create_collection(name=IMAGE_COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    for pdf_file in pdf_files:
        print("\n" + "="*80)
        print(f"RUNNING MEMORY-SAFE MULTIMODAL INGESTION FOR: {pdf_file.name}")
        print("="*80)

        # Idempotency Tracking Checklist
        check_exist = text_collection.get(where={"source_book": pdf_file.name}, limit=1)
        if len(check_exist["ids"]) > 0:
            print(f"[SKIP] '{pdf_file.name}' is already completely indexed. Skipping.")
            continue

        # Step 1: Layout-Aware Text and Visual Data Extraction
        markdown_content, visual_paths = extract_pdf_data_smart_pymupdf(pdf_file, pdf_file.name)
        print(f"[METRICS] Extracted {len(markdown_content)} characters & {len(visual_paths)} diagrams.")

        captions_dictionary = {}

        # -------------------------------------------------------------
        # PHASE 1: LOAD QWEN2-VL & GENERATE HIGH-ACCURACY CAPTIONS
        # -------------------------------------------------------------
        if visual_paths:
            print(f"\n[PHASE 1/2] Loading {VLM_MODEL_NAME} onto GPU for Expert Captioning...")
            caption_model = Qwen2VLForConditionalGeneration.from_pretrained(
                VLM_MODEL_NAME, torch_dtype=torch.float16, device_map="cuda"
            )
            caption_processor = AutoProcessor.from_pretrained(VLM_MODEL_NAME)
            print("[PHASE 1/2] Qwen2-VL is live. Commencing description loop...")

            for img_path in visual_paths:
                try:
                    pil_image = Image.open(img_path).convert("RGB")
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": pil_image},
                                {"type": "text", "text": "Describe this technical diagram, chart, or video waveform in detail for a professional RAG system."},
                            ],
                        }
                    ]
                    text_prompt = caption_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = caption_processor(text=[text_prompt], images=pil_image, padding=True, return_tensors="pt").to("cuda")
                    
                    with torch.no_grad():
                        generated_ids = caption_model.generate(**inputs, max_new_tokens=256)
                        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
                        clean_caption = caption_processor.batch_decode(
                            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                        )[0]
                    
                    captions_dictionary[img_path] = clean_caption
                    print(f"[GEN-SUCCESS] Caption created for: {os.path.basename(img_path)}")
                except Exception as img_err:
                    print(f"[WARN] Failed captioning for {img_path}: {img_err}")
                    captions_dictionary[img_path] = f"Extracted visual diagram from source book ({os.path.basename(img_path)})"

            # CRITICAL HANDOVER: Evict Qwen2-VL completely!
            print("[INFO] Phase 1 complete. Purging Qwen2-VL execution context from VRAM...")
            del caption_model
            del caption_processor
            clear_gpu_memory()
            print("[INFO] VRAM successfully reclaimed. Proceeding to Phase 2.")

        # -------------------------------------------------------------
        # PHASE 2: LOAD BGE-LARGE & CLIP-H FOR 1024-DIM EMBEDDINGS
        # -------------------------------------------------------------
        print(f"\n[PHASE 2/2] Loading {TEXT_MODEL_NAME} & {IMAGE_MODEL_NAME} (Dual 1024-dim Generators)...")
        text_model = SentenceTransformer(TEXT_MODEL_NAME, device="cuda")
        
        clip_model = CLIPModel.from_pretrained(IMAGE_MODEL_NAME).to("cuda")
        clip_processor = CLIPProcessor.from_pretrained(IMAGE_MODEL_NAME)
        print("[PHASE 2/2] Embedding pipelines are fully armed on CUDA.")

        # --- TRACK 1: TEXT PROCESSING ENGINE ---
        if markdown_content.strip():
            print("[BGE-TEXT] Launching Markdown Chunker...")
            chunks = text_splitter.split_text(markdown_content)
            print(f"[BGE-TEXT] Synthesized {len(chunks)} structural passages.")
            
            formatted_chunks = [f"passage: {c}" for c in chunks]
            text_embeddings = text_model.encode(formatted_chunks, show_progress_bar=True)
            if hasattr(text_embeddings, "tolist"):
                text_embeddings = text_embeddings.tolist()
            
            txt_ids, txt_docs, txt_meta = [], [], []
            for idx, chunk in enumerate(chunks):
                txt_ids.append(str(uuid.uuid4()))
                txt_docs.append(chunk)
                txt_meta.append({
                    "type": "text", "source_book": pdf_file.name, "category": category, "chunk_number": idx, "model": TEXT_MODEL_NAME
                })
            
            safe_batch_insert(text_collection, txt_ids, txt_docs, text_embeddings, txt_meta)
            print(f"[SUCCESS] Wrote semantic text chunks to '{TEXT_COLLECTION_NAME}'")

# --- TRACK 2: DIAGRAM & IMAGE PROCESSING ENGINE (CLIP ViT-H-14) ---
        if visual_paths:
            print(f"[CLIP-VISION] Vectorizing {len(visual_paths)} diagrams into 1024-dimensions...")
            img_ids, img_docs, img_embeddings, img_meta = [], [], [], []
            
            for img_path in visual_paths:
                try:
                    pil_image = Image.open(img_path).convert("RGB")
                    caption_text = captions_dictionary.get(img_path, "")
                    
                    with torch.no_grad():
                        clip_inputs = clip_processor(images=pil_image, return_tensors="pt").to("cuda")
                        
                        # Get the output from the model
                        image_features = clip_model.get_image_features(**clip_inputs)
                        
                        # ========================================================
                        # THE FIX: Extract the raw tensor if an object was returned
                        # ========================================================
                        if not isinstance(image_features, torch.Tensor):
                            # It usually lives in .image_embeds or .pooler_output
                            if hasattr(image_features, 'image_embeds'):
                                image_features = image_features.image_embeds
                            else:
                                image_features = image_features.pooler_output
                        
                        # Now safely normalize vector outputs for strict cosine matching
                        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                        image_vector = image_features.cpu().numpy().flatten().tolist()
                    
                    img_ids.append(str(uuid.uuid4()))
                    img_docs.append(f"Visual Reference Caption: {caption_text} | Filename: {os.path.basename(img_path)}")
                    img_embeddings.append(image_vector)
                    img_meta.append({
                        "type": "image",
                        "source_book": pdf_file.name,
                        "category": category,
                        "image_path": os.path.abspath(img_path),
                        "model": IMAGE_MODEL_NAME,
                        "auto_caption": caption_text 
                    })
                except Exception as clip_err:
                    print(f"[WARN] Skipped CLIP embedding for {img_path}: {clip_err}")
            
            if img_ids:
                safe_batch_insert(image_collection, img_ids, img_docs, img_embeddings, img_meta)
                print(f"[SUCCESS] Wrote visual diagrams and captions to '{IMAGE_COLLECTION_NAME}'")

        # --- FINAL CLEANUP BEFORE NEXT VOLUME CYCLE ---
        print("[INFO] Ingestion Cycle Complete. Flushing Phase 2 models...")
        del text_model
        del clip_model
        del clip_processor
        clear_gpu_memory()
        print("[INFO] VRAM completely reset.")


if __name__ == "__main__":
    print("\n" + "#"*60)
    print("LAUNCHING VRAM-OPTIMIZED SEQUENTIAL MULTIMODAL INGESTION")
    print("#"*60)

    # Process narrative books folder (directorial styles, script subtexts)
    process_hybrid_directory_sequentially(NARRATIVE_BOOKS_PATH, category="narrative")

    # Process technical books folder (technical documentation, research papers)
    process_hybrid_directory_sequentially(TECHNICAL_BOOKS_PATH, category="technical")
    print("\n[HYBRID COMPLETE] Pipeline Finished Successfully!\n")