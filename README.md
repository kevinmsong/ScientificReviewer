# ScientificReviewer

Multi-expert Streamlit peer review for papers, grants, and posters with AI dialogue and PDF summary. You upload a PDF, configure a panel of AI reviewers (OpenAI GPT-4o or Google Gemini), let them respond to each other over one or more rounds, optionally add a GPT-4o moderator, and download the whole discussion as a PDF.

> **AI-generated reviews.** Every review, score and summary is produced by a large language model. It can be wrong, miss problems, or invent details, and it is not a substitute for expert peer review.
>
> Inputs (including uploaded documents) are sent to the third-party model API named above. API keys belong in Streamlit secrets or environment variables and must never be committed.

Status: prototype (in-app caption "v2.3.0 - Enhanced Dialogue Mode").

## What it does

- Extracts the text of an uploaded PDF with PyMuPDF and sends it to 1-10 configurable reviewers. Each reviewer has a name/expertise, editable review guidelines, a model choice, and a critique style from -2 (extremely harsh) to 2 (extremely lenient).
- Provides default guideline prompts for three review types (Paper, Grant, Poster) and three rating scales: Paper Score (-2 to 2), Star Rating (1-5) and NIH Scale (1 = exceptional to 9 = poor).
- Runs 1-5 discussion iterations. With two or more reviewers, each reviewer also writes a dialogue response to the other reviews, and from the second iteration on each reviewer sees the previous iteration's reviews and responses.
- With two or more reviewers, an optional moderator (on by default) writes an interim or final summary each iteration, plus a final analysis over all reviews.
- Shows an average score (parsed from the review and dialogue text) and offers a downloadable `review_summary.pdf` built with ReportLab.

### Models actually called

- **GPT-4o reviewer:** model ID `gpt-4o` through LangChain `ChatOpenAI`, temperature `0.1 + 0.1 * critique style` clamped to at least 0.1 (so 0.1-0.3 in practice).
- **Gemini 2.0 Flash reviewer:** model ID `gemini-2.0-flash-exp` through the `google-generativeai` package, with library default settings.
- **Moderator:** model ID `gpt-4o` through LangChain `ChatOpenAI`, temperature 0.1.

## Quick start

Requires an OpenAI API key, a Gemini API key, or both, depending on which models you pick (see [Configure API keys](#3-configure-api-keys)).

### 1. Create a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

`requirements.txt` is unpinned, but the code uses legacy LangChain imports (`langchain.chat_models.ChatOpenAI`, `langchain.schema.HumanMessage`) that no longer exist in LangChain 1.x. Install with LangChain held below 1.0 (checked with `langchain` 0.3.30 and `langchain-community` 0.3.31 on Python 3.13):

```bash
pip install -r requirements.txt "langchain<1.0" "langchain-community<0.4"
```

A plain `pip install -r requirements.txt` currently installs LangChain 1.x, and the app then fails at startup with `ImportError: cannot import name 'ChatOpenAI' from 'langchain.chat_models'`.

### 3. Configure API keys

The script reads keys only from Streamlit secrets (`st.secrets`), not from environment variables. Create `.streamlit/secrets.toml` (keep it out of version control):

```toml
openai_api_key = "YOUR_OPENAI_API_KEY"
gemini_api_key = "YOUR_GEMINI_API_KEY"
```

- `openai_api_key` is needed for any GPT-4o reviewer and for the moderator. The moderator always uses GPT-4o, even when every reviewer is Gemini.
- `gemini_api_key` is needed only for Gemini reviewers.
- A key is read only when a model that needs it is used. If it is missing, the app stops with an error when you click **Start Review**.

### 4. Run

```bash
streamlit run ScientificReviewer.py
```

Then:

1. Pick a rating scale and review type.
2. Set the number of reviewers and discussion iterations.
3. Optionally enable the moderator (when more than one reviewer).
4. Configure each reviewer's name, model, guidelines, and critique style.
5. Upload a PDF and click **Start Review**.

## How it works

Everything is in one file, `ScientificReviewer.py`.

1. `extract_pdf_content` concatenates the text of every page with PyMuPDF (`fitz`). It also extracts embedded images, but they are discarded and never sent to a model.
2. Each reviewer's prompt is its guideline text plus an "Approach" sentence chosen by the critique style and a "Scoring" sentence for the selected rating scale (`adjust_prompt_style`).
3. For each iteration, every reviewer receives its prompt plus the **full document text** in a single request (`process_chunk_memoryless`). Agents are stateless: context from earlier rounds is passed by pasting the previous iteration's reviews and dialogue into the prompt (`get_iteration_prompt`).
4. With two or more reviewers, each reviewer gets a dialogue prompt containing the full document again and the other reviewers' reviews (`get_dialogue_prompt`, `process_expert_dialogue`).
5. If the moderator is enabled, it summarizes the iteration (`run_moderation`) and, at the end, writes a final analysis over all reviews from all iterations.
6. Scores are pulled from each review and dialogue response with the regular expression `score[:\s]*(-?\d+\.?\d*)`. The last match per reviewer per iteration is kept, and the "Average Score" is the mean over all reviewers and iterations.
7. The reviews, dialogue, average score and final analysis are converted from simple Markdown to ReportLab paragraphs and offered as a PDF download.

API calls per run: each iteration makes one call per reviewer, one more per reviewer for dialogue (when there are two or more reviewers), and one moderator call if enabled. The final moderator analysis adds one more call. Each reviewer and dialogue call carries the full document text.

## Privacy

- The full extracted text of the uploaded PDF is sent to OpenAI and/or Google, once per reviewer call and again in every dialogue call. Reviews (which can quote the document) are sent to the moderator. Do not upload confidential manuscripts, grant applications or papers you have been asked to review, or other material you are not permitted to share with these providers.
- The app logs the first 200 characters of the document text at INFO level on every reviewer call, so they end up in the server's logs.

## Status and limitations

Prototype. Known issues in the current code (documented here, not fixed):

- **Legacy dependencies.** Requires `langchain<1.0` (see [Install dependencies](#2-install-dependencies)). Gemini uses the `google-generativeai` package and the experimental model ID `gemini-2.0-flash-exp`. If Google stops serving that ID, Gemini reviewers return an error message instead of a review.
- **No chunking.** The whole document goes into each prompt even though the helper is named `process_chunk_memoryless`. Long documents, and later iterations that also carry earlier reviews, can exceed a model's context window.
- **Text only.** Images and figures are not sent to the models, so the Poster review's "Visual Design & Organization" criterion is judged from extracted text alone. Scanned PDFs without a text layer give the reviewers no content (there is no OCR).
- **Errors look like reviews.** If a model call fails, the error text (for example `[Error: ...]`) is stored as a successful review, shown in the UI, passed to the other reviewers, and included in the PDF.
- **Fragile scoring.** The average depends on the model writing "score" followed by a number. Section scores, ranges or other numbers after the word "score" can be picked up, and reviews without a match are left out of the average.
- **NIH scale label.** For the NIH Scale (1-9), the average is rounded to an even number before it is looked up against the odd-numbered labels, so the lookup never matches and the assessment shows the raw average (for example "Score 4.5") instead of a label such as "Competitive".
- **Unused imports.** `openai.OpenAI`, `base64` and `tiktoken` are imported but not used. `tiktoken` still has to be installed because the import runs at startup.
- **Cost.** Every run spends API credits on the configured keys. Anyone who can open a deployed copy spends the deployer's credits, since there is no login and no way for visitors to supply their own key.

## License

Released under the [MIT License](LICENSE).
