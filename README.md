



\# AI Dungeon Master



A local, voice-driven AI Dungeon Master powered by Ollama's Mistral model and Chroma vector stores. \*\*Work in progress\*\* - this is an experimental prototype, not yet production-ready. Expect some LangChain deprecation warnings during use.



---



\## Features



\* 🎙️ Push-to-talk voice interaction with real-time transcription

\* 🧠 Persistent memory using Chroma DB for rules, lore, and session history

\* 🏰 Dynamic story generation based on character details



---



\## System Requirements



1\. \*\*Python 3.10 or newer\*\*

2\. \*\*Ollama CLI\*\* installed and configured



&nbsp;  Download from \[ollama.com](https://ollama.com)  

&nbsp;  Add to system PATH  

&nbsp;  Preload the model:

&nbsp;  ```bash

&nbsp;  ollama pull mistral

&nbsp;  ```



> Important: The GUI won't download models automatically. You must run `ollama pull mistral` first.



---



\## Installation



1\. Clone the repository:

&nbsp;  ```bash

&nbsp;  git clone https://github.com/LevanusCoram/AI-Dungeon-Master.git

&nbsp;  cd AI-Dungeon-Master

&nbsp;  ```



2\. Set up virtual environment:

&nbsp;  ```bash

&nbsp;  python -m venv .venv

&nbsp;  .\\.venv\\Scripts\\activate

&nbsp;  ```



3\. Install dependencies:

&nbsp;  ```bash

&nbsp;  pip install -r requirements.txt

&nbsp;  ```



4\. Initialize databases:

&nbsp;  ```bash

&nbsp;  python ingest.py

&nbsp;  ```



5\. Launch the application:

&nbsp;  ```bash

&nbsp;  python gui\_app.py

&nbsp;  ```



---



\## First Run Guide



1\. Add character/world details in the right panel

2\. Click \*\*Start Adventure\*\* to begin

3\. Hold the microphone button to speak actions, release to process



---



\## File Structure



```

├── app.py             # Core application logic

├── gui\_app.py         # User interface

├── ingest.py          # Database builder

├── rulebook.txt       # Game rules

├── lorebook.txt       # World lore

├── requirements.txt   # Dependencies

└── .gitignore         # Build exclusions

```



---



\## Ollama Setup



1\. Download installer: \[ollama.com/download](https://ollama.com/download)

2\. Pull the model:

&nbsp;  ```bash

&nbsp;  ollama pull mistral

&nbsp;  ```

3\. Verify installation:

&nbsp;  ```bash

&nbsp;  ollama list

&nbsp;  ```



---



\## Troubleshooting



\* \*\*Installation errors\*\*: Ensure virtual environment is active

\* \*\*Model issues\*\*: Verify Ollama service is running

\* \*\*Warning messages\*\*: LangChain deprecations can be ignored



---



\## License



MIT License



Copyright (c) 2025 LevanusCoram



Permission is hereby granted, free of charge, to any person obtaining a copy

of this software and associated documentation files (the "Software"), to deal

in the Software without restriction, including without limitation the rights

to use, copy, modify, merge, publish, distribute, sublicense, and/or sell

copies of the Software, and to permit persons to whom the Software is

furnished to do so, subject to the following conditions:



THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR

IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,

FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE

AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER

LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,

OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE

SOFTWARE.



© 2025 LevanusCoram







