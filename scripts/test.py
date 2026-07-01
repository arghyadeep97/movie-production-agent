import os
import uuid
from pathlib import Path
import torch
import open_clip
from PIL import Image
from sentence_transformers import SentenceTransformer
import chromadb

# Importing Docling components for layout-aware PDF parsing using local GPU
#  Correct import structure
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter
from docling.datamodel.pipeline_options import RapidOcrOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import PdfFormatOption

# Using Markdown Text Splitter instead of recursive character splitter to preserve document structure
from langchain_text_splitters import MarkdownTextSplitter

# =========================================================
# 1. GLOBAL PATH AND COLLECTION CONFIGURATIONS
# =========================================================
TECHNICAL_BOOKS_PATH = "../books/technical_optimized"
#NARRATIVE_BOOKS_PATH = "../books/narrative"
CHROMA_DB_PATH = "../chroma_db"
IMAGE_OUTPUT_DIR = "../extracted_images"

# Defining two separate ChromaDB collections for multimodal search isolation
TEXT_COLLECTION_NAME = "hybrid_text_collection"
IMAGE_COLLECTION_NAME = "hybrid_image_collection"

# Models chosen for high-accuracy embedding generation on RTX 4060
TEXT_MODEL_NAME = "BAAI/bge-large-en-v1.5" # 1024-Dimension state-of-the-art text model
IMAGE_MODEL_NAME = "coca_ViT-L-14"          # CoCa CLIP variant capable of embedding AND captioning
IMAGE_PRETRAINED = "mscoco_finetuned_laion2b_s13b_b90k"

# Optimal chunk sizes for processing rich filmmaking textbooks without losing flow
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
CHROMA_BATCH_SIZE = 2000 

# Ensure the local image folder exists on disk to save extracted diagrams
os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)


# =========================================================
# 2. INITIALIZE MODELS AND ACCELERATE WITH CUDA (RTX 4060)
# =========================================================
print("\n[1/4] Loading BGE-Large Text Embedding Model onto GPU...")
text_model = SentenceTransformer(TEXT_MODEL_NAME, device="cuda")

print("[2/4] Loading CoCa CLIP Multimodal Vision Model (Image + Text Towers)...")
vision_model, _, preprocess = open_clip.create_model_and_transforms(
    IMAGE_MODEL_NAME, 
    pretrained=IMAGE_PRETRAINED, 
    device="cuda"
)
vision_tokenizer = open_clip.get_tokenizer(IMAGE_MODEL_NAME)

print("[3/4] Configuring Advanced Docling PDF Pipeline with PyTorch GPU OCR...")
pipeline_options = PdfPipelineOptions()
# Switching the OCR backend to 'torch' routes all layout/text detection through your RTX 4060 GPU
#pipeline_options.ocr_options = RapidOcrOptions(backend="torch") 
pipeline_options.do_ocr = False
pipeline_options.images_scale = 0.5             # Enhances image resolution before extraction
pipeline_options.generate_picture_images = True # Tells Docling to isolate and crop diagrams/storyboards

docling_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
print("[4/4] All local AI models and parsers loaded perfectly on CUDA.\n")


# =========================================================
# 3. CHROMADB INFRASTRUCTURE INITIALIZATION
# =========================================================
print("[INFO] Connecting to Persistent ChromaDB Storage...")
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

# Initialize isolated vectorspaces for BGE Text vectors and CLIP Image vectors
text_collection = chroma_client.get_or_create_collection(name=TEXT_COLLECTION_NAME)
image_collection = chroma_client.get_or_create_collection(name=IMAGE_COLLECTION_NAME)
print("[INFO] Multimodal Hybrid collections are live and synced.\n")


# =========================================================
# 4. TEXT SPLITTER CONFIGURATION (MARKDOWN ORIENTED)
# =========================================================
# Docling outputs Markdown, so MarkdownTextSplitter ensures chunks break naturally at headers/paragraphs
text_splitter = MarkdownTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)


# =========================================================
# 5. EMBEDDING & CAPTIONING COMPUTATION FUNCTIONS
# =========================================================
def get_bge_text_embeddings(chunks):
    """Computes dense vectors for text chunks using BGE-Large with mandatory RAG prefix."""
    # BGE-Large requires the 'passage: ' instruction prefix for document indexing
    formatted_chunks = [f"passage: {c}" for c in chunks]
    embeddings = text_model.encode(
        formatted_chunks,
        batch_size=32, # Batching optimizes CUDA core utilization on RTX 4060
        show_progress_bar=False,
        normalize_embeddings=True # Ensures cosine similarity queries work accurately
    )
    return embeddings.tolist()


def get_clip_image_embedding_and_caption(image_path):
    """Processes a raw image to generate both its semantic vector AND a textual caption using CoCa CLIP."""
    pil_image = Image.open(image_path).convert("RGB")
    # Preprocess converts image to normalized tensors and pushes them to GPU VRAM
    image_tensor = preprocess(pil_image).unsqueeze(0).to("cuda")
    
    with torch.no_grad(), torch.cuda.amp.autocast():
        # Step 1: Generate Visual Feature Vectors (Image Embedding)
        image_features = vision_model.encode_image(image_tensor)
        image_features /= image_features.norm(dim=-1, keepdim=True) # Normalize vector magnitudes
        image_vector = image_features.cpu().numpy().flatten().tolist()
        
        # Step 2: Generate Textual Description (Captioning) using CoCa's Generative Decoder
        generated_text = vision_model.generate(image_tensor)
        decoded_caption = open_clip.decode(generated_text[0])
        # Clean up CLIP syntax tokens from the output string
        clean_caption = decoded_caption.split("<end_of_text>")[0].replace("<start_of_text>", "").strip()
        
    return image_vector, clean_caption


# =========================================================
# 6. LAYOUT-AWARE PDF PARSING VIA DOCLING
# =========================================================
def extract_pdf_data_via_docling(pdf_path, book_name):
    """Parses complex document layouts using Docling to extract unified markdown and cropped diagrams."""
    print(f"[DOCLING-PARSE] Analyzing layout structure for: {pdf_path}")
    
    # Run the layout parsing engine (Executes text detection, table parsing, and object bounding)
    conversion_result = docling_converter.convert(pdf_path)
    
    # Export entire book into Markdown. This keeps images represented inline as markdown image tags
    markdown_content = conversion_result.document.export_to_markdown()
    
    saved_image_paths = []
    # Intercept all graphical/picture artifacts caught by Docling's vision system
    for element, _ in conversion_result.document.iterate_items():
        if element.label == "Picture":
            # Generate a clean, structured unique filename for every storyboard/diagram found
            img_name = f"{Path(book_name).stem}_diagram_{uuid.uuid4().hex[:8]}.png"
            img_save_path = os.path.join(IMAGE_OUTPUT_DIR, img_name)
            
            # Save the cropped PIL image object safely to the local disk
            element.image.pil_image.save(img_save_path, format="PNG")
            saved_image_paths.append(img_save_path)
            
    return markdown_content, saved_image_paths


# =========================================================
# 7. CHROMADB SAFE BATCH WRITER
# =========================================================
def safe_batch_insert(collection, ids, documents, embeddings, metadatas):
    """Segments massive data payloads into safe chunks to prevent memory overflows or DB crashes."""
    for i in range(0, len(ids), CHROMA_BATCH_SIZE):
        collection.add(
            ids=ids[i:i + CHROMA_BATCH_SIZE],
            documents=documents[i:i + CHROMA_BATCH_SIZE],
            embeddings=embeddings[i:i + CHROMA_BATCH_SIZE],
            metadatas=metadatas[i:i + CHROMA_BATCH_SIZE]
        )


# =========================================================
# 8. DIRECTORY INGESTION PIPELINE Execution
# =========================================================
def process_hybrid_directory(directory_path, category):
    """Scans book folders, runs deep extraction, generates embeddings, and saves to ChromaDB."""
    pdf_files = list(Path(directory_path).glob("*.pdf"))
    print(f"\n[START] Scanning {len(pdf_files)} textbooks inside folder: {directory_path}")

    for pdf_file in pdf_files:
        print("\n" + "="*70)
        print(f"RUNNING ADVANCED MULTIMODAL INGESTION FOR: {pdf_file.name}")
        print("="*70)

        # Idempotency Check: Skip processing if this specific textbook has already been indexed
        check_exist = text_collection.get(where={"source_book": pdf_file.name}, limit=1)
        if len(check_exist["ids"]) > 0:
            print(f"[SKIP] '{pdf_file.name}' is already completely indexed. Skipping.")
            continue

        # Execute layout-aware extraction
        markdown_content, visual_paths = extract_pdf_data_via_docling(pdf_file, pdf_file.name)
        print(markdown_content[:3000])
        print(f"[METRICS] Successfully extracted {len(markdown_content)} characters & {len(visual_paths)} cinematic diagrams.")

        # --- TRACK 1: TEXT PROCESSING ENGINE (BGE LARGE) ---
        if markdown_content.strip():
            # Splits the layout-aware markdown file into contextual chunks
            chunks = text_splitter.split_text(markdown_content)
            print(f"[BGE-TEXT] Embedding {len(chunks)} structural markdown passages via GPU...")
            text_embeddings = get_bge_text_embeddings(chunks)
            
            txt_ids, txt_docs, txt_meta = [], [], []
            for idx, chunk in enumerate(chunks):
                txt_ids.append(str(uuid.uuid4()))
                txt_docs.append(chunk) # The chunk retains text AND references to inline images
                txt_meta.append({
                    "type": "text",
                    "source_book": pdf_file.name,
                    "category": category,
                    "chunk_number": idx,
                    "model": TEXT_MODEL_NAME
                })
            
            # Commit text passages to ChromaDB
            safe_batch_insert(text_collection, txt_ids, txt_docs, text_embeddings, txt_meta)
            print(f"[SUCCESS] Wrote text chunks to '{TEXT_COLLECTION_NAME}'")

        # --- TRACK 2: DIAGRAM & IMAGE PROCESSING ENGINE (CoCa CLIP) ---
        if visual_paths:
            print(f"[CLIP-VISION] Processing {len(visual_paths)} extracted diagrams through CoCa Core...")
            img_ids, img_docs, img_embeddings, img_meta = [], [], [], []
            
            for img_path in visual_paths:
                try:
                    # Simultaneously generate image features (vector) and text description (caption)
                    embedding, caption_text = get_clip_image_embedding_and_caption(img_path)
                    
                    img_ids.append(str(uuid.uuid4()))
                    # SAVING THE CAPTION INSIDE THE DOCUMENT FIELD. 
                    # This allows the image collection to be searched via standard text queries.
                    img_docs.append(f"Visual Reference Caption: {caption_text} | Filename: {os.path.basename(img_path)}")
                    img_embeddings.append(embedding)
                    img_meta.append({
                        "type": "image",
                        "source_book": pdf_file.name,
                        "category": category,
                        "image_path": os.path.abspath(img_path),
                        "model": IMAGE_MODEL_NAME,
                        "auto_caption": caption_text # Kept in metadata for easy agent lookups
                    })
                except Exception as img_err:
                    print(f"[WARN] Skipped damaged/corrupt artifact {img_path}: {img_err}")
            
            # Commit visual matrices to ChromaDB
            if img_ids:
                safe_batch_insert(image_collection, img_ids, img_docs, img_embeddings, img_meta)
                print(f"[SUCCESS] Wrote visual diagrams and captions to '{IMAGE_COLLECTION_NAME}'")
        
        # Clear CUDA memory cache after finishing each book to maintain optimum RTX 4060 VRAM levels
        torch.cuda.empty_cache()


# =========================================================
# 9. MAIN SYSTEM EXECUTION CONTROLLER
# =========================================================
if __name__ == "__main__":
    print("\n" + "#"*60)
    print("LAUNCHING LOCAL MULTIMODAL RAG INGESTION PIPELINE")
    print("#"*60)

    # Ingest technical pipeline (Processes lighting charts, blocking sheets, camera guides)
    process_hybrid_directory(TECHNICAL_BOOKS_PATH, category="technical")

    # Ingest narrative pipeline (Processes director styles, script subtexts, pacing theory)
    #process_hybrid_directory(NARRATIVE_BOOKS_PATH, category="narrative")

    print("\n[HYBRID COMPLETE] BGE Text Database & CoCa CLIP Image Database are synced and ready for Socratic Queries!\n")
