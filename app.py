import streamlit as st
from datasets import load_dataset, Dataset, DatasetDict
from huggingface_hub import HfApi, login, create_repo
import pandas as pd
from datetime import datetime
import os
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(
    page_title="Darija Translation Tool",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =======================
# CONFIGURATION
# =======================
DEFAULT_DATASET = "databricks/databricks-dolly-15k"
DEFAULT_SPLIT = "train"
TRANSLATION_FIELDS = {
    'instruction': 'darija_instruction',
    'input': 'darija_input',
    'context': 'darija_context',
    'output': 'darija_output',
    'response': 'darija_response',
    'text': 'darija_text'
}
ROWS_PER_PAGE = 100
SYNC_INTERVAL = 5  # Sync to HF every N translations

# Get HF token from environment or Streamlit secrets
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    try:
        HF_TOKEN = st.secrets.get("HF_TOKEN", None)
    except:
        HF_TOKEN = None

# =======================
# LOCAL STORAGE COMPONENT
# =======================
def inject_local_storage_script():
    """Inject JavaScript for local storage operations"""
    st.markdown("""
    <script>
    // Save to local storage
    function saveToLocalStorage(key, value) {
        try {
            localStorage.setItem(key, JSON.stringify(value));
            return true;
        } catch (e) {
            console.error('Failed to save to localStorage:', e);
            return false;
        }
    }
    
    // Load from local storage
    function loadFromLocalStorage(key) {
        try {
            const value = localStorage.getItem(key);
            return value ? JSON.parse(value) : null;
        } catch (e) {
            console.error('Failed to load from localStorage:', e);
            return null;
        }
    }
    
    // Expose functions to Streamlit
    window.saveTranslation = saveToLocalStorage;
    window.loadTranslation = loadFromLocalStorage;
    </script>
    """, unsafe_allow_html=True)

# =======================
# AUTHENTICATION
# =======================
@st.cache_resource
def authenticate_hf():
    """Authenticate with Hugging Face - cached to avoid rate limits"""
    if HF_TOKEN:
        try:
            login(token=HF_TOKEN, add_to_git_credential=False, write_permission=True)
            api = HfApi(token=HF_TOKEN)
            user_info = api.whoami(token=HF_TOKEN)
            return True, user_info['name']
        except Exception as e:
            return False, str(e)
    return False, "No HF_TOKEN found"

# =======================
# HELPER FUNCTIONS
# =======================

@st.cache_data(ttl=3600)
def load_hf_dataset(dataset_id: str, split: str = "train"):
    """Load dataset from Hugging Face with caching"""
    try:
        dataset = load_dataset(dataset_id, split=split)
        return dataset
    except Exception as e:
        st.error(f"Failed to load dataset: {e}")
        return None

def get_dataset_length(dataset):
    """Get total length of dataset efficiently"""
    return len(dataset)

def get_row_range(dataset, start_idx: int, end_idx: int):
    """Get a range of rows from dataset efficiently"""
    try:
        return dataset.select(range(start_idx, min(end_idx, len(dataset))))
    except:
        return None

def get_translation_state(dataset_id: str):
    """Get or initialize translation state for a dataset"""
    state_key = f"translations_{dataset_id.replace('/', '_')}"
    
    if state_key not in st.session_state:
        st.session_state[state_key] = {}
    
    return st.session_state[state_key]

def save_translation(dataset_id: str, row_idx: int, field_translations: dict):
    """
    Save translations for specific fields - ONLY UPDATE NON-EMPTY FIELDS
    Never overwrite existing translations with empty values
    """
    translations = get_translation_state(dataset_id)
    
    # Get existing translations for this row
    if row_idx in translations:
        existing = translations[row_idx].get('translations', {})
    else:
        existing = {}
        translations[row_idx] = {
            'translations': {},
            'timestamp': datetime.now().isoformat(),
            'translator': st.session_state.get('hf_username', 'anonymous')
        }
    
    # Update only fields that have content (non-empty)
    for field, value in field_translations.items():
        if value.strip() != "":  # Only save non-empty translations
            existing[field] = value
    
    # Update the translations
    translations[row_idx]['translations'] = existing
    translations[row_idx]['timestamp'] = datetime.now().isoformat()

def is_translated(dataset_id: str, row_idx: int) -> bool:
    """Check if a row has been translated"""
    translations = get_translation_state(dataset_id)
    if row_idx not in translations:
        return False
    
    field_translations = translations[row_idx].get('translations', {})
    return any(v.strip() != "" for v in field_translations.values())

def get_next_untranslated(dataset_id: str, total_rows: int, current_idx: int = 0) -> int:
    """Find the next untranslated row"""
    for offset in range(1, total_rows + 1):
        idx = (current_idx + offset) % total_rows
        if not is_translated(dataset_id, idx):
            return idx
    return current_idx

def calculate_progress(dataset_id: str, total_rows: int):
    """Calculate translation progress"""
    translations = get_translation_state(dataset_id)
    translated_count = sum(1 for t in translations.values() if any(
        v.strip() != "" for v in t.get('translations', {}).values()
    ))
    percentage = (translated_count / total_rows * 100) if total_rows > 0 else 0
    return translated_count, percentage

def sync_to_hf(dataset_id: str, original_dataset, output_repo: str, hf_username: str):
    """
    Sync translations to Hugging Face
    Returns (success, message)
    """
    if not HF_TOKEN:
        return False, "No HF token"
    
    translations = get_translation_state(dataset_id)
    
    try:
        full_repo_name = f"{hf_username}/{output_repo}"
        
        # Create repository if it doesn't exist
        api = HfApi(token=HF_TOKEN)
        try:
            create_repo(
                repo_id=full_repo_name,
                repo_type="dataset",
                private=False,
                token=HF_TOKEN,
                exist_ok=True
            )
        except Exception as e:
            if "already exists" not in str(e).lower():
                return False, f"Repo creation failed: {str(e)}"
        
        # Convert original dataset to dict
        data_dict = {col: original_dataset[col] for col in original_dataset.column_names}
        
        # Add translation columns for each field
        for source_field, target_field in TRANSLATION_FIELDS.items():
            if source_field in original_dataset.column_names:
                translations_list = []
                for idx in range(len(original_dataset)):
                    if idx in translations:
                        field_trans = translations[idx].get('translations', {}).get(source_field, '')
                        translations_list.append(field_trans)
                    else:
                        translations_list.append("")
                data_dict[target_field] = translations_list
        
        # Add metadata
        translators = []
        timestamps = []
        for idx in range(len(original_dataset)):
            if idx in translations:
                translators.append(translations[idx].get('translator', 'anonymous'))
                timestamps.append(translations[idx].get('timestamp', ''))
            else:
                translators.append("")
                timestamps.append("")
        
        data_dict['translator'] = translators
        data_dict['translation_timestamp'] = timestamps
        
        # Create and push dataset
        new_dataset = Dataset.from_dict(data_dict)
        new_dataset.push_to_hub(
            full_repo_name,
            token=HF_TOKEN,
            private=False
        )
        
        return True, f"Synced to https://huggingface.co/datasets/{full_repo_name}"
    
    except Exception as e:
        return False, f"Sync failed: {str(e)}"

def should_sync(dataset_id: str):
    """Check if we should sync to HF based on translation count"""
    if 'sync_counter' not in st.session_state:
        st.session_state.sync_counter = 0
    
    st.session_state.sync_counter += 1
    
    if st.session_state.sync_counter >= SYNC_INTERVAL:
        st.session_state.sync_counter = 0
        return True
    
    return False

def export_to_csv(dataset_id: str, original_dataset):
    """Export translations to CSV for backup"""
    translations = get_translation_state(dataset_id)
    
    rows = []
    for idx in range(len(original_dataset)):
        row = original_dataset[idx]
        translation_info = translations.get(idx, {})
        field_translations = translation_info.get('translations', {})
        
        row_data = {
            'dataset_id': dataset_id,
            'row_index': idx,
            'translator': translation_info.get('translator', ''),
            'timestamp': translation_info.get('timestamp', '')
        }
        
        # Add original and translated fields
        for field in ['instruction', 'input', 'context', 'output', 'response', 'text']:
            if field in row:
                row_data[f'english_{field}'] = row[field]
                row_data[f'darija_{field}'] = field_translations.get(field, '')
        
        rows.append(row_data)
    
    df = pd.DataFrame(rows)
    return df

def save_state_to_file(dataset_id: str):
    """Save translation state to a JSON file for backup"""
    translations = get_translation_state(dataset_id)
    filename = f"translations_{dataset_id.replace('/', '_')}.json"
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(translations, f, ensure_ascii=False, indent=2)
        return True, filename
    except Exception as e:
        return False, str(e)

def load_state_from_file(dataset_id: str, file_content: str):
    """Load translation state from uploaded JSON file"""
    try:
        translations = json.loads(file_content)
        state_key = f"translations_{dataset_id.replace('/', '_')}"
        
        # Convert string keys back to integers
        converted = {}
        for key, value in translations.items():
            converted[int(key)] = value
        
        st.session_state[state_key] = converted
        return True, len(converted)
    except Exception as e:
        return False, str(e)

# =======================
# MAIN APP
# =======================

def main():
    st.title("🇩🇿 Darija Translation Tool")
    st.markdown("*Translate instruction datasets from English to Algerian Darija*")
    
    # Inject local storage script
    inject_local_storage_script()
    
    # Check authentication
    is_authenticated, auth_message = authenticate_hf()
    
    if not is_authenticated:
        st.error(f"⚠️ Hugging Face Authentication Failed: {auth_message}")
        st.info("""
        **Setup Instructions:**
        1. Get your HF token from: https://huggingface.co/settings/tokens
        2. Create a `.env` file with: `HF_TOKEN=your_token_here`
        3. Or add HF_TOKEN to Streamlit secrets (for deployed apps)
        4. Restart the app
        """)
        st.stop()
    else:
        st.session_state.hf_username = auth_message
        st.success(f"✅ Authenticated as: **{auth_message}**")
    
    # Initialize session state
    if 'current_row_idx' not in st.session_state:
        st.session_state.current_row_idx = 0
    if 'dataset_loaded' not in st.session_state:
        st.session_state.dataset_loaded = False
    if 'sidebar_page' not in st.session_state:
        st.session_state.sidebar_page = 0
    if 'auto_sync_enabled' not in st.session_state:
        st.session_state.auto_sync_enabled = True
    if 'output_repo_name' not in st.session_state:
        st.session_state.output_repo_name = None
    if 'sync_counter' not in st.session_state:
        st.session_state.sync_counter = 0
    if 'last_sync_time' not in st.session_state:
        st.session_state.last_sync_time = None
    
    # =======================
    # SIDEBAR: Dataset Config
    # =======================
    with st.sidebar:
        st.header("📂 Dataset Configuration")
        
        dataset_id = st.text_input(
            "Source Dataset (from Hugging Face)",
            value=DEFAULT_DATASET,
            help="Any public HF dataset, e.g., tatsu-lab/alpaca"
        )
        
        split = st.text_input("Split", value=DEFAULT_SPLIT)
        
        if st.button("Load Dataset", type="primary"):
            with st.spinner("Loading dataset..."):
                dataset = load_hf_dataset(dataset_id, split)
                if dataset is not None:
                    st.session_state.dataset = dataset
                    st.session_state.dataset_id = dataset_id
                    st.session_state.dataset_loaded = True
                    st.session_state.current_row_idx = 0
                    
                    # Set default output repo name
                    default_name = dataset_id.split('/')[-1] + "-darija"
                    st.session_state.output_repo_name = default_name
                    
                    st.success(f"Loaded {len(dataset)} rows")
                    st.rerun()
        
        st.divider()
        
        # =======================
        # AUTO-SYNC CONFIGURATION
        # =======================
        if st.session_state.dataset_loaded:
            st.header("🔄 Sync Settings")
            
            auto_sync = st.checkbox(
                "Enable Auto-Sync to HF",
                value=st.session_state.auto_sync_enabled,
                help=f"Automatically sync to HF every {SYNC_INTERVAL} translations"
            )
            st.session_state.auto_sync_enabled = auto_sync
            
            if auto_sync:
                output_repo = st.text_input(
                    "Output Dataset Name",
                    value=st.session_state.output_repo_name,
                    help=f"Will save to: {st.session_state.hf_username}/[name]"
                )
                st.session_state.output_repo_name = output_repo
                st.info(f"📍 Auto-sync every {SYNC_INTERVAL} saves")
                st.caption(f"Counter: {st.session_state.sync_counter}/{SYNC_INTERVAL}")
                
                if st.session_state.last_sync_time:
                    st.caption(f"Last sync: {st.session_state.last_sync_time}")
            
            # Manual sync button
            if st.button("🔄 Sync Now", use_container_width=True):
                if st.session_state.output_repo_name:
                    with st.spinner("Syncing to Hugging Face..."):
                        success, message = sync_to_hf(
                            st.session_state.dataset_id,
                            st.session_state.dataset,
                            st.session_state.output_repo_name,
                            st.session_state.hf_username
                        )
                        if success:
                            st.success(f"✅ {message}")
                            st.session_state.last_sync_time = datetime.now().strftime("%H:%M:%S")
                            st.session_state.sync_counter = 0
                        else:
                            st.error(f"❌ {message}")
                else:
                    st.warning("Please set output dataset name first")
            
            st.divider()
            
            # =======================
            # BACKUP/RESTORE
            # =======================
            st.header("💾 Backup & Restore")
            
            with st.expander("💾 Save Progress"):
                if st.button("Save to JSON", use_container_width=True):
                    success, result = save_state_to_file(st.session_state.dataset_id)
                    if success:
                        with open(result, 'r', encoding='utf-8') as f:
                            st.download_button(
                                "⬇️ Download Backup",
                                f.read(),
                                file_name=result,
                                mime="application/json"
                            )
                        st.success(f"✅ Backup ready: {result}")
                    else:
                        st.error(f"❌ Failed: {result}")
            
            with st.expander("📂 Load Progress"):
                uploaded_file = st.file_uploader("Upload JSON backup", type=['json'])
                if uploaded_file is not None:
                    content = uploaded_file.read().decode('utf-8')
                    success, result = load_state_from_file(st.session_state.dataset_id, content)
                    if success:
                        st.success(f"✅ Loaded {result} translations!")
                        st.rerun()
                    else:
                        st.error(f"❌ Failed: {result}")
            
            with st.expander("📥 Download CSV"):
                if st.button("Generate CSV"):
                    df = export_to_csv(st.session_state.dataset_id, st.session_state.dataset)
                    csv = df.to_csv(index=False)
                    st.download_button(
                        "⬇️ Download CSV",
                        csv,
                        file_name=f"{st.session_state.dataset_id.replace('/', '_')}_darija_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
            
            st.divider()
        
        # =======================
        # SIDEBAR: Row Navigation
        # =======================
        if st.session_state.dataset_loaded:
            dataset = st.session_state.dataset
            dataset_id = st.session_state.dataset_id
            total_rows = get_dataset_length(dataset)
            current_idx = st.session_state.current_row_idx
            
            st.header("📋 Rows")
            
            # Progress
            translated_count, progress_pct = calculate_progress(dataset_id, total_rows)
            st.metric("Progress", f"{progress_pct:.1f}%", f"{translated_count}/{total_rows}")
            st.progress(progress_pct / 100)
            
            st.divider()
            
            # Filter
            filter_option = st.radio(
                "Show:",
                ["All", "Untranslated", "Translated"],
                horizontal=True
            )
            
            # Pagination controls
            current_page = st.session_state.sidebar_page
            total_pages = (total_rows + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
            
            col_prev, col_page, col_next = st.columns([1, 2, 1])
            
            with col_prev:
                if st.button("◀", disabled=(current_page == 0), use_container_width=True):
                    st.session_state.sidebar_page = max(0, current_page - 1)
                    st.rerun()
            
            with col_page:
                st.markdown(f"**Page {current_page + 1} / {total_pages}**")
            
            with col_next:
                if st.button("▶", disabled=(current_page >= total_pages - 1), use_container_width=True):
                    st.session_state.sidebar_page = min(total_pages - 1, current_page + 1)
                    st.rerun()
            
            # Calculate row range for current page
            start_idx = current_page * ROWS_PER_PAGE
            end_idx = min(start_idx + ROWS_PER_PAGE, total_rows)
            
            st.markdown(f"**Rows {start_idx + 1} - {end_idx} of {total_rows}**")
            
            # Quick jump to row
            with st.expander("🎯 Jump to Row"):
                jump_to = st.number_input(
                    "Row number",
                    min_value=0,
                    max_value=total_rows - 1,
                    value=current_idx,
                    step=1
                )
                if st.button("Go", use_container_width=True):
                    st.session_state.current_row_idx = jump_to
                    st.session_state.sidebar_page = jump_to // ROWS_PER_PAGE
                    st.rerun()
            
            # Load only the current page of rows
            page_rows = get_row_range(dataset, start_idx, end_idx)
            
            if page_rows is None:
                st.error("Failed to load rows")
                return
            
            # Scrollable row list
            rows_container = st.container(height=400)
            
            with rows_container:
                for page_idx in range(len(page_rows)):
                    actual_idx = start_idx + page_idx
                    row = page_rows[page_idx]
                    is_trans = is_translated(dataset_id, actual_idx)
                    
                    # Apply filter
                    if filter_option == "Untranslated" and is_trans:
                        continue
                    if filter_option == "Translated" and not is_trans:
                        continue
                    
                    # Get preview text
                    preview = row.get('instruction', row.get('text', ''))[:50]
                    if len(preview) == 50:
                        preview += "..."
                    
                    # Color coding
                    emoji = "🟢" if is_trans else "🔴"
                    
                    # Button for each row
                    if st.button(
                        f"{emoji} Row {actual_idx}: {preview}",
                        key=f"row_{actual_idx}",
                        use_container_width=True
                    ):
                        st.session_state.current_row_idx = actual_idx
                        st.rerun()
    
    # =======================
    # MAIN PANEL: Translation Interface
    # =======================
    if not st.session_state.dataset_loaded:
        st.info("👈 Load a dataset from the sidebar to begin")
        
        st.markdown("---")
        st.header("📖 How It Works")
        st.markdown(f"""
        ### 🚀 Features:
        
        **✨ Instant Save:**
        - All translations are saved instantly to memory
        - No delays or waiting for uploads
        
        **🔄 Smart Sync:**
        - Auto-syncs to Hugging Face every {SYNC_INTERVAL} translations
        - Or click "Sync Now" anytime
        
        **🛡️ Never Lose Progress:**
        - Empty fields won't overwrite existing translations
        - Download JSON backups anytime
        - Restore from backup if needed
        
        **📝 Multi-Field Translation:**
        - Translate instruction, context, and response separately
        - Skip empty fields automatically
        
        ### Tips:
        - Use natural Algerian Darija expressions
        - Keep the original meaning intact
        - Leave fields empty if you're not ready to translate them
        """)
        
        return
    
    # Load current row
    dataset = st.session_state.dataset
    dataset_id = st.session_state.dataset_id
    current_idx = st.session_state.current_row_idx
    total_rows = get_dataset_length(dataset)
    
    if current_idx >= total_rows:
        current_idx = 0
        st.session_state.current_row_idx = 0
    
    # Load only the current row
    current_row_data = get_row_range(dataset, current_idx, current_idx + 1)
    if current_row_data is None or len(current_row_data) == 0:
        st.error("Failed to load current row")
        return
    
    current_row = current_row_data[0]
    
    # Header
    col_header, col_sync = st.columns([3, 1])
    with col_header:
        st.header(f"Row {current_idx + 1} of {total_rows}")
    with col_sync:
        if st.session_state.auto_sync_enabled:
            st.caption(f"🔄 Sync: {st.session_state.sync_counter}/{SYNC_INTERVAL}")
    
    # Get existing translations
    translations = get_translation_state(dataset_id)
    existing_translations = translations.get(current_idx, {}).get('translations', {})
    
    # Translation guide (collapsible)
    with st.expander("💡 Quick Tips", expanded=False):
        st.markdown("""
        - **Leave fields empty** if you don't want to translate them yet
        - **Empty fields will NOT overwrite** your previous translations
        - Translations are **saved instantly** to memory
        - Auto-syncs to HF in the background
        """)
    
    # Two columns: English | Darija
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🇬🇧 English (Original)")
    
    with col2:
        st.subheader("🇩🇿 Darija Translation")
    
    # Collect translations for all fields
    field_translations = {}
    
    # Display and translate each field
    translatable_fields = ['instruction', 'input', 'context', 'output', 'response', 'text']
    
    for field in translatable_fields:
        if field in current_row and current_row[field]:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"**{field.title()}:**")
                st.text_area(
                    f"english_{field}",
                    value=current_row[field],
                    height=150,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"eng_{field}_{current_idx}"
                )
            
            with col2:
                st.markdown(f"**Darija {field.title()}:**")
                darija_value = st.text_area(
                    f"darija_{field}",
                    value=existing_translations.get(field, ''),
                    height=150,
                    placeholder=f"ترجم {field} هنا... (اتركه فارغ إذا لم تترجمه بعد)",
                    label_visibility="collapsed",
                    key=f"darija_{field}_{current_idx}"
                )
                field_translations[field] = darija_value
    
    # Action buttons
    st.markdown("---")
    col_btn1, col_btn2, col_btn3 = st.columns([2, 1, 1])
    
    with col_btn1:
        if st.button("✅ Save & Next", type="primary", use_container_width=True):
            # Save translations (only non-empty fields will be updated)
            save_translation(dataset_id, current_idx, field_translations)
            st.success("💾 Saved instantly!")
            
            # Check if we should sync to HF
            if st.session_state.auto_sync_enabled and st.session_state.output_repo_name:
                if should_sync(dataset_id):
                    with st.spinner("Syncing to HF..."):
                        success, message = sync_to_hf(
                            dataset_id,
                            dataset,
                            st.session_state.output_repo_name,
                            st.session_state.hf_username
                        )
                        if success:
                            st.success("✅ Synced to HF!")
                            st.session_state.last_sync_time = datetime.now().strftime("%H:%M:%S")
            
            # Jump to next untranslated
            next_idx = get_next_untranslated(dataset_id, total_rows, current_idx)
            st.session_state.current_row_idx = next_idx
            
            # Update sidebar page if needed
            new_page = next_idx // ROWS_PER_PAGE
            if new_page != st.session_state.sidebar_page:
                st.session_state.sidebar_page = new_page
            
            st.rerun()
    
    with col_btn2:
        if st.button("⏭️ Skip", use_container_width=True):
            next_idx = get_next_untranslated(dataset_id, total_rows, current_idx)
            st.session_state.current_row_idx = next_idx
            
            # Update sidebar page if needed
            new_page = next_idx // ROWS_PER_PAGE
            if new_page != st.session_state.sidebar_page:
                st.session_state.sidebar_page = new_page
            
            st.rerun()
    
    with col_btn3:
        if st.button("💾 Save Only", use_container_width=True):
            save_translation(dataset_id, current_idx, field_translations)
            st.success("💾 Saved!")

if __name__ == "__main__":
    main()