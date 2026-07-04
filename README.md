# Personal Gemini Assistant

## Setup

1. Install Python 3.10 or newer.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your Gemini API key.
4. Fill in `Sarim_AI_Assistant_Profile.txt` using clear headings and one fact per line.
5. Run:

   ```bash
   python personal_assistant.py
   ```

The first run creates `.profile_embeddings.json`. Later runs reuse it unless the profile or embedding settings change.

## Useful commands

- `/remember <fact>` stores a new fact explicitly.
- `/reload` rebuilds the profile index after manual edits.
- `/sources` displays the profile chunks used for the previous answer.
- `/debug on` displays retrieval scores.
- `/clear` clears the current session's chat history.

## Privacy

The profile text is sent to the Gemini API when embeddings are created, and retrieved profile chunks are sent when answers are generated. Do not store passwords, API keys, banking credentials, private keys, or other secrets in the profile.
