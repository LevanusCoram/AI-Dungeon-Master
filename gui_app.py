import sys, subprocess, os
from tkinter import messagebox

if len(sys.argv) > 1 and sys.argv[1] == "olmapull":
    try:
        subprocess.run(["ollama", "pull", "mistral"], check=True)
    except Exception as e:
        messagebox.showerror("Model Setup Failed", f"Could not pull Mistral model:\n{e}")
    sys.exit(0)

import tkinter as tk
from tkinter import ttk, scrolledtext
import threading
import queue
import warnings
import numpy as np
import sounddevice as sd
import soundfile as sf
import tempfile
from datetime import datetime
import shutil
from langchain.schema import Document
import builtins, re

warnings.filterwarnings("ignore")

if not (os.path.exists("db_rules") and os.path.exists("db_lore") and os.path.exists("db_session")):
    try:
        messagebox.showinfo("Setup", "Initializing databases from text files. This may take a minute…")
        subprocess.run([sys.executable, "ingest.py"], check=True)
        print("Database initialization complete.")
    except Exception as e:
        messagebox.showerror(
            "Setup Failed",
            f"Could not initialize databases:\n{str(e)}\n\n"
            "Please check your .txt files and try again."
        )
        sys.exit(1)

        
_real_print = builtins.print
def print(*args, **kwargs):
    msg = args[0] if args else ""
    if isinstance(msg, str) and re.match(r"Number of requested results \d+ is greater than number of elements", msg):
        return
    _real_print(*args, **kwargs)
    
def check_and_fix_chroma_db():
    """Check if Chroma DBs exist and are accessible, recreate if needed"""
    db_dirs = ["./db_rules", "./db_lore", "./db_session"]
    
    for db_dir in db_dirs:
        if os.path.exists(db_dir):
            try:
                from langchain_community.vectorstores import Chroma
                from langchain_community.embeddings import HuggingFaceEmbeddings
                embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                test_db = Chroma(embedding_function=embeddings, persist_directory=db_dir)
                test_db.get()
            except Exception as e:
                print(f"Database {db_dir} is corrupted. Backing up and recreating...")
                backup_dir = f"{db_dir}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                shutil.move(db_dir, backup_dir)
                print(f"Backed up to {backup_dir}")

check_and_fix_chroma_db()

try:
    from app import (
        process_audio, speak_text, extract_and_process_memories,
        generate_opening_scene, session_db, whisper_model,
        is_player_character_fact, memory_extraction_chain, 
        get_existing_memories_summary
    )
    from langchain.schema import Document
except Exception as e:
    print(f"Error importing from app.py: {e}")
    print("Please ensure app.py is in the same directory and all dependencies are installed.")
    import sys
    sys.exit(1)

class AIDungeonMasterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Dungeon Master")
        self.root.geometry("1200x800")
        
        style = ttk.Style()
        style.theme_use('clam')
        
        self.recording = False
        self.audio_chunks = []
        self.samplerate = 16000
        self.session_started = False
        self.opening_scene_generated = False
        self.stream = None
        
        self.message_queue = queue.Queue()
        
        self.setup_gui()
        
        self.process_queue()
        
        self.log_message("Welcome to AI Dungeon Master! Add character info and click 'Start Adventure' to begin.")

        self.root.after(200, self.display_instructions_popup)
    
    def setup_gui(self):
        """Create the GUI layout"""
        main_container = ttk.Frame(self.root)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        left_panel = ttk.Frame(main_container)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        title_label = ttk.Label(left_panel, text="AI Dungeon Master", 
                                font=('Arial', 16, 'bold'))
        title_label.pack(pady=(0, 10))
        
        conv_frame = ttk.LabelFrame(left_panel, text="Adventure Log", padding=10)
        conv_frame.pack(fill=tk.BOTH, expand=True)
        
        self.conversation_text = scrolledtext.ScrolledText(
            conv_frame, wrap=tk.WORD, height=25, width=60,
            font=('Arial', 10), bg='#f5f5f5'
        )
        self.conversation_text.pack(fill=tk.BOTH, expand=True)
        
        self.conversation_text.tag_config("player", foreground="#0066cc", font=('Arial', 10, 'bold'))
        self.conversation_text.tag_config("dm", foreground="#cc0000", font=('Arial', 10, 'italic'))
        self.conversation_text.tag_config("system", foreground="#666666", font=('Arial', 9))
        self.conversation_text.tag_config("timestamp", foreground="#999999", font=('Arial', 8))
        
        self.conversation_text.config(state=tk.DISABLED)
        
        right_panel = ttk.Frame(main_container)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(5, 0))
        
        control_frame = ttk.LabelFrame(right_panel, text="Controls", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.start_btn = ttk.Button(
            control_frame, text="🎮 Start Adventure", 
            command=self.start_adventure, style='Accent.TButton'
        )
        self.start_btn.pack(fill=tk.X, pady=2)
        
        self.rec_btn = ttk.Button(
            control_frame, text="🎤 Hold to Record", 
            state=tk.DISABLED
        )
        self.rec_btn.pack(fill=tk.X, pady=2)
        
        self.rec_btn.bind('<ButtonPress-1>', self.start_recording)
        self.rec_btn.bind('<ButtonRelease-1>', self.stop_recording)
        
        ttk.Button(
            control_frame, text="🗑️ Clear Log", 
            command=self.clear_conversation
        ).pack(fill=tk.X, pady=2)
        
        memory_frame = ttk.LabelFrame(right_panel, text="Session Memory", padding=10)
        memory_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        ttk.Label(memory_frame, text="Add Character/World Info:").pack(anchor=tk.W)
        self.memory_entry = scrolledtext.ScrolledText(
            memory_frame, wrap=tk.WORD, height=6, width=35,
            font=('Arial', 9)
        )
        self.memory_entry.pack(fill=tk.X, pady=(5, 10))
        
        ttk.Button(
            memory_frame, text="➕ Add to Memory", 
            command=self.add_memory
        ).pack(fill=tk.X)
        
        ttk.Label(memory_frame, text="Current Session Memories:").pack(anchor=tk.W, pady=(10, 5))
        self.memories_list = scrolledtext.ScrolledText(
            memory_frame, wrap=tk.WORD, height=10, width=35,
            font=('Arial', 8), state=tk.DISABLED, bg='#f9f9f9'
        )
        self.memories_list.pack(fill=tk.BOTH, expand=True)
        
        self.update_memories_display()
        
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(
            self.root, textvariable=self.status_var, 
            relief=tk.SUNKEN, anchor=tk.W
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 5))
        
        ttk.Button(
            right_panel, text="❌ Quit", 
            command=self.quit_app
        ).pack(side=tk.BOTTOM, fill=tk.X)
    
    def process_queue(self):
        """Process messages from other threads"""
        try:
            while True:
                msg_type, msg_data = self.message_queue.get_nowait()
                
                if msg_type == "log":
                    self.log_message(msg_data)
                elif msg_type == "conversation":
                    speaker, text = msg_data
                    self.add_to_conversation(speaker, text)
                elif msg_type == "update_memories":
                    self.update_memories_display()
                elif msg_type == "enable_recording":
                    self.rec_btn.config(state=tk.NORMAL)
                    
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self.process_queue)
    
    def log_message(self, message):
        """Update status bar"""
        self.status_var.set(message)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
    
    def add_to_conversation(self, speaker, text):
        """Add text to conversation display"""
        self.conversation_text.config(state=tk.NORMAL)
        
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.conversation_text.insert(tk.END, f"[{timestamp}] ", "timestamp")
        
        if speaker == "Player":
            self.conversation_text.insert(tk.END, f"{speaker}: ", "player")
            self.conversation_text.insert(tk.END, f"{text}\n\n")
        elif speaker == "DM":
            self.conversation_text.insert(tk.END, f"{speaker}: ", "dm")
            self.conversation_text.insert(tk.END, f"{text}\n\n")
        else:
            self.conversation_text.insert(tk.END, f"{text}\n\n", "system")
        
        self.conversation_text.see(tk.END)
        self.conversation_text.config(state=tk.DISABLED)
    
    def clear_conversation(self):
        """Clear the conversation log"""
        self.conversation_text.config(state=tk.NORMAL)
        self.conversation_text.delete(1.0, tk.END)
        self.conversation_text.config(state=tk.DISABLED)
        self.log_message("Conversation log cleared")
    
    def add_memory(self):
        """Add memory manually"""
        memory_text = self.memory_entry.get("1.0", tk.END).strip()
        if not memory_text:
            messagebox.showwarning("No Memory", "Please enter some information to add to memory.")
            return
        
        try:
            session_db.add_documents([Document(page_content=memory_text)])
            session_db.persist()
            
            self.memory_entry.delete("1.0", tk.END)
            self.update_memories_display()
            
            if is_player_character_fact(memory_text):
                self.add_to_conversation("System", f"Added player character info: {memory_text}")
            else:
                self.add_to_conversation("System", f"Added to memory: {memory_text}")
            
            self.log_message("Memory added successfully")
            
        except Exception as e:
            self.log_message(f"Error adding memory: {str(e)}")
            print(f"Full error: {e}")
    
    def update_memories_display(self):
        """Update the memories list display"""
        try:
            result = session_db.get()
            
            self.memories_list.config(state=tk.NORMAL)
            self.memories_list.delete(1.0, tk.END)
            
            if result and 'documents' in result and result['documents']:
                documents = result['documents']
                for doc_content in reversed(documents[-20:]):
                    self.memories_list.insert(tk.END, f"• {doc_content}\n")
            else:
                self.memories_list.insert(tk.END, "No memories yet. Add character info to begin!")
            
            self.memories_list.config(state=tk.DISABLED)
        except Exception as e:
            print(f"Error updating memories: {e}")
            self.memories_list.config(state=tk.NORMAL)
            self.memories_list.delete(1.0, tk.END)
            self.memories_list.insert(tk.END, "Error loading memories")
            self.memories_list.config(state=tk.DISABLED)
    
    def start_adventure(self):
        """Generate opening scene from character info"""
        if self.opening_scene_generated and not self.session_started:
            response = messagebox.askyesno(
                "New Adventure", 
                "An opening scene was already generated. Generate a new one?"
            )
            if not response:
                return
        
        try:
            result = session_db.get()
            if not result or 'documents' not in result or not result['documents']:
                messagebox.showinfo(
                    "No Character Info", 
                    "Please add character information first using the memory section."
                )
                return
            
            player_info = []
            documents = result['documents']
            
            for doc_content in documents:
                if is_player_character_fact(doc_content):
                    player_info.append(doc_content)
            
            if not player_info:
                messagebox.showinfo(
                    "No Character Info", 
                    "No player character information found. Please add details like:\n"
                    "• My character is a dwarf warrior\n"
                    "• I am a level 3 rogue named Shadowblade\n"
                    "• Playing as an elf wizard"
                )
                return
            
            self.log_message("Generating opening scene...")
            
            def generate():
                try:
                    combined_info = "\n".join(player_info)
                    opening_scene = generate_opening_scene(combined_info)
                    
                    self.message_queue.put(("conversation", ("DM", opening_scene)))
                    self.message_queue.put(("log", "Adventure started! You can now record your actions."))
                    self.message_queue.put(("enable_recording", None))
                    
                    speak_text(opening_scene)

                    self.extract_memories_gui("", opening_scene)
                    
                    self.session_started = True
                    self.opening_scene_generated = True
                    
                except Exception as e:
                    self.message_queue.put(("log", f"Error generating scene: {str(e)}"))
            
            threading.Thread(target=generate, daemon=True).start()
            
        except Exception as e:
            self.log_message(f"Error starting adventure: {str(e)}")
            print(f"Full error: {e}")
    
    def start_recording(self, event=None):
        """Start recording (push-to-talk)"""
        if self.rec_btn['state'] == 'disabled':
            return
            
        if not self.recording:
            self.recording = True
            self.audio_chunks = []
            self.rec_btn.config(text="🔴 Recording...")
            self.log_message("Recording... Release to stop")
            
            def audio_callback(indata, frames, time, status):
                if status:
                    print(status, file=sys.stderr)
                if self.recording:
                    audio_data = indata.copy()
                    if audio_data.ndim == 1:
                        audio_data = audio_data.reshape(-1, 1)
                    self.audio_chunks.append(audio_data)
            
            try:
                self.stream = sd.InputStream(
                    callback=audio_callback,
                    samplerate=self.samplerate,
                    channels=1,
                    dtype='float32'
                )
                self.stream.start()
            except Exception as e:
                self.log_message(f"Recording error: {str(e)}")
                self.recording = False
                self.rec_btn.config(text="🎤 Hold to Record")
    
    def stop_recording(self, event=None):
        """Stop recording and process"""
        if not self.recording:
            return
        
        self.recording = False
        self.rec_btn.config(text="🎤 Hold to Record")
        self.log_message("Processing audio...")
        
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        
        if self.audio_chunks:
            threading.Thread(target=self.process_recording, daemon=True).start()
        else:
            self.log_message("No audio recorded")
    
    def process_recording(self):
        """Process recorded audio"""
        temp_path = None
        try:
            recording = np.concatenate(self.audio_chunks, axis=0)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                sf.write(tmp_file.name, recording, self.samplerate)
                temp_path = tmp_file.name
            
            transcript, response = process_audio(temp_path)
            
            if not transcript or transcript == "No speech detected.":
                self.message_queue.put(("log", "No speech detected"))
                return
            
            self.message_queue.put(("conversation", ("Player", transcript)))
            self.message_queue.put(("conversation", ("DM", response)))
            self.message_queue.put(("log", "Ready"))
            
            speak_text(response)

            self.extract_memories_gui(transcript, response)
            
        except Exception as e:
            self.message_queue.put(("log", f"Error processing: {str(e)}"))
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except:
                    pass
    
    def extract_memories_gui(self, player_input, dm_response):
        """Extract memories with GUI permission dialog"""
        try:
            existing_memories = get_existing_memories_summary()
            conversation_exchange = f"Player: {player_input}\nDM: {dm_response}"
            
            extraction_result = memory_extraction_chain.run(
                conversation_exchange=conversation_exchange,
                existing_memories=existing_memories
            ).strip()
            
            if extraction_result.upper() == "NONE" or not extraction_result:
                return
            
            raw = [line.strip() for line in extraction_result.split('\n') if '|' in line]
            print("DEBUG ▶ raw memory lines:", raw)
            seen = set()
            memory_lines = []
            for line in raw:
                if line not in seen:
                    seen.add(line)
                    memory_lines.append(line)
            print("DEBUG ▶ unique memory_lines:", memory_lines)

            for memory_line in memory_lines:
                parts = memory_line.split('|', 1)
                if len(parts) != 2:
                    print(f"DEBUG ▶ Skipping malformed memory line: {memory_line}")
                    continue
                category, summary = parts[0].strip(), parts[1].strip()
                
                def add_this_memory(cat=category, sum=summary):
                    memory_doc = Document(page_content=f"[{cat.upper()}] {sum}")
                    session_db.add_documents([memory_doc])
                    session_db.persist()
                    self.update_memories_display()
                    self.log_message(f"Added {cat} memory")
                
                resp = messagebox.askyesno(
                    "New Memory Detected",
                    f"Category: {category.upper()}\n"
                    f"Summary: {summary}\n\n"
                    "Add to session memory?"
                )
                if resp:
                    add_this_memory()
                    
        except Exception as e:
            print(f"Memory extraction error: {e}")
    

    def display_instructions_popup(self):
        """Display the instructions pop-up."""
        instructions_text = """Welcome to the AI Dungeon Master!

Here’s how to get started:

1. Add Character & World Info
   • Use the text box on the right to input character traits, backstory, world lore of your choice, etc.
   • Character traits provided in a similar format to the first example are required to start the adventure.
   • Examples:
     - My character is a changeling bard named F who seeks freedom.
     - The land of Dementilieu is ruled by a wraith named Saidra.

2. Click “Start Adventure”
   • The AI will generate a unique opening scene based on your input.
   • This scene will also be narrated using text-to-speech.

3. Interact Using Your Voice
   • Hold the “Hold to Record” button to speak your actions.
   • Release the button to process and respond.

4. Memories Will Be Detected
   • After each scene, the AI extracts key memories (e.g. locations, events, characters).
   • You’ll be asked to approve each memory before it’s saved. Verify that the memory is correct before approving it, don't hesitate to deny wrong memories (the model is prone to hallucination).

5. View and Manage Memories
   • All approved memories appear on the right under “Current Session Memories”.
   • Use this to track plot progress, character facts, and world lore.

Tip: You can clear the log at any time with the 🗑️ button.

Please be patient and await responses from the AI before responding. This is still a work in progress.
Let the story unfold. Have fun!"""
        
        messagebox.showinfo("INSTRUCTIONS", instructions_text)

    def quit_app(self):
        """Clean shutdown"""
        if self.stream:
            self.stream.stop()
            self.stream.close()
        self.root.quit()

def main():
    if not whisper_model:
        messagebox.showerror(
            "Initialization Error",
            "Whisper model not loaded. Please check your installation."
        )
        return
    
    root = tk.Tk()
    app = AIDungeonMasterGUI(root)
    
    root.protocol("WM_DELETE_WINDOW", app.quit_app)
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.quit_app()

if __name__ == "__main__":
    main()
