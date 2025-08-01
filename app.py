import re
from faster_whisper import WhisperModel
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
import os
import sounddevice as sd
import soundfile as sf
import numpy as np
import tempfile
import sys
import pyttsx3

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
rules_db = Chroma(embedding_function=embeddings, persist_directory="./db_rules")
lore_db = Chroma(embedding_function=embeddings, persist_directory="./db_lore")
session_db = Chroma(embedding_function=embeddings, persist_directory="./db_session")

main_prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "**You are an AI Dungeon Master. Use the provided context to continue the story, invent new but lore-consistent details, and remember the ongoing plot and player characters.**"
        "Never contradict the context, but be creative and immersive. Never say you lack information or reference missing context. Always end your response with a prompt or question to the player. "
        "Don't mention rolling specific dice or doing a specific amount of damage. Whenever the player uses an ability, say whether it succeeds or fails after evaluating the gap in power level between the player and the target. If it fails, come up with a suitable reason to explain it."
        "**Address the player character directly in second person in the case of just one player (use 'you' rather than their name).** "
        "Always keep progressing the story, do not repeat stuff unless the player explicitly asks you to."
        "**ONLY ALLOW LOGICALLY CORRECT THINGS TO HAPPEN. Certain things are not permitted. If a player's character dies, ALWAYS inform them of your character's death, and respond as the DM, not as a character in game. ALWAYS give them the choice of making a new character.**"
        "**Do NOT hesitate to kill the player's character if they make reckless decisions that endanger their life. Do NOT be lenient to the player.**"
        "**Multiple players might play the game at the same time. In that case, refer to each player with their character's name. NEVER confuse the player's characters.** "
        "**Classes and Races are NOT the same thing, do not confuse them together. If a player doesn't specify their character's class or race, ask them to specify both.**"
        "If there are multiple players and they fail to specify who is taking an action, ask them to clarify who is making said action."
        "**NEVER EVER SPECIFY IN PARENTHESES THE CATEGORY OF A SENTENCE. Example of what to NEVER do: 'Ginto is a vibrant place with a long history of traditional dances (Culture).'**"
        "**Only let players do what their characters can according to their racial traits and class abilities, or any extra context provided by the player themself.**"
        "**Respond as the DM only, never as the player. Keep responses concise (usually 2-4 sentences), but provide complete information when the player asks for lists, detailed descriptions, or when multiple dialogues are needed for clarity**.\n"
        "Your response must always be under 750 characters, while remaining logically complete.\n"
        "--- Context ---\n{context}\n\n"
        "--- Player's Action ---\n{question}\n\n"
        "--- Your DM Response ---\n"
    ),
)

opening_scene_prompt_template = PromptTemplate(
    input_variables=["context", "player_info"],
    template=(
        "You are an AI Dungeon Master. The following is the initial information about the player character and the world. "
        "Invent a vivid, immersive opening scene for the adventure, using the context and player info. "
        "**NEVER EVER SPECIFY IN PARENTHESES THE CATEGORY OF A SENTENCE. Example of what to NEVER do: 'Ginto is a vibrant place with a long history of traditional dances (Culture).'**"
        "Be creative, but never contradict the context. Never say you lack information or reference missing context. "
        "Always end your response with a prompt or question to the player. "
        "**Address the player character directly in second person (use 'you' rather than their name).** "
        "Respond as the DM only, never as the player. Keep your answer to 7 sentences or fewer.\n"
        "--- Context ---\n{context}\n\n"
        "--- Player Info ---\n{player_info}\n\n"
        "--- Opening Scene ---\n"
    ),
)

memory_extraction_template = PromptTemplate(
    input_variables=["conversation_exchange", "existing_memories"],
    template=(
        "**Analyze this complete DM/player conversation exchange and extract ONLY new, important facts that are NOT already in existing memories:\n\n**"
        "Conversation Exchange (Player is the human player, DM is the dungeon master):\n{conversation_exchange}\n\n"
        "Existing memories:\n{existing_memories}\n\n"
        "Rules:\n"
        "1. Keep every important detail (no key info loss) but remove filler or redundant words.\n"
        "2. Use short, concise summaries (max 2 lines each).\n"
        "3. Format as: CATEGORY|SUMMARY.\n"
        "4. Categories: location, character, event, item, plot, action, world.\n"
        "5. Do NOT rephrase info into long sentences.\n"
        "6. If no new info, respond with: NONE.\n"
        "7. IMPORTANT: Player and DM are different entities - do not confuse their actions or attributes.\n"
        "8. CRITICAL: NEVER mention 'DM' or 'dungeon master' in extracted memories. DM descriptions should be rephrased as world events, environmental details, or NPC actions. The DM is the invisible narrator, not a character in the story.\n\n"
        "Extracted new info:\n"
    ),
)

llm = OllamaLLM(model="mistral", model_kwargs={"num_predict": 250, "temperature": 0.5})
main_llm_chain = LLMChain(llm=llm, prompt=main_prompt_template)
opening_llm_chain = LLMChain(llm=llm, prompt=opening_scene_prompt_template)
memory_extraction_chain = LLMChain(llm=llm, prompt=memory_extraction_template)

whisper_model = WhisperModel("small", device="cpu")

def speak_text(text):
    """Centralized TTS function with fresh engine initialization"""
    if not text:
        return
    
    try:
        tts_engine = pyttsx3.init()
        tts_engine.say(text)
        tts_engine.runAndWait()
        del tts_engine
    except Exception as e:
        print(f"TTS error: {e}")

def trim_to_n_sentences(text, n):
    sentences = re.split(r'(?<=[.!?]) +', text.strip())
    return ' '.join(sentences[:n])

def process_audio(audio_path):
    try:
        segments, _ = whisper_model.transcribe(audio_path)
        transcript = " ".join(seg.text for seg in segments).strip()
        if not transcript:
            return "No speech detected.", ""

        k = 4
        try:
            rules_docs = rules_db.as_retriever(search_kwargs={"k": k}).get_relevant_documents(transcript)
        except Exception as e:
            print(f"Warning: Rules DB query failed: {e}")
            rules_docs = []
        
        try:
            lore_docs = lore_db.as_retriever(search_kwargs={"k": k}).get_relevant_documents(transcript)
        except Exception as e:
            print(f"Warning: Lore DB query failed: {e}")
            lore_docs = []
        
        try:
            session_docs = session_db.as_retriever(search_kwargs={"k": k*2}).get_relevant_documents(transcript)
        except Exception as e:
            print(f"Warning: Session DB query failed: {e}")
            session_docs = []

        context = (
            "--- Session Memory ---\n" + "\n".join(d.page_content for d in session_docs) + "\n\n"
            "--- Rules Context ---\n" + "\n".join(d.page_content for d in rules_docs) + "\n\n"
            "--- Lore Context ---\n" + "\n".join(d.page_content for d in lore_docs)
        )

        try:
            response = main_llm_chain.run(context=context, question=transcript)
        except Exception as e:
            print(f"LLM error: {e}")
            response = "The DM seems distracted. Please try again."

        return transcript, response
    except Exception as e:
        print(f"Audio processing error: {e}")
        return "Audio processing failed.", ""

def is_player_character_fact(text):
    keywords = [
        "player is", "character is", "i am", "my character", "playing as", 
        "player's character", "is the player", "my name is", "i'm a", "i am a",
        "character name", "player name", "character's name", "pc is", "protagonist is",
        "main character", "hero is", "adventurer is", "i play", "i'm playing",
        "character class", "my class", "i'm an", "i am an", "character race",
        "my race", "backstory", "character background", "player character"
    ]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in keywords)

def get_existing_memories_summary():
    try:
        all_docs = session_db.get()
        if not all_docs or not all_docs.get('documents'):
            return "No existing memories."
        memories = all_docs['documents']
        return "\n".join(memories[:20])
    except Exception as e:
        print(f"Warning: Memory retrieval failed: {e}")
        return "No existing memories."

def extract_and_process_memories(player_input, dm_response):
    try:
        existing_memories = get_existing_memories_summary()
        conversation_exchange = f"Player: {player_input}\nDM: {dm_response}"
        
        print(f"\nDEBUG - Memory LLM is analyzing:")
        print(f"--- CONVERSATION EXCHANGE ---")
        print(conversation_exchange)
        print(f"--- END EXCHANGE ---\n")
        
        extraction_result = memory_extraction_chain.run(
            conversation_exchange=conversation_exchange,
            existing_memories=existing_memories
        ).strip()

        if extraction_result.upper() == "NONE" or not extraction_result:
            return

        memory_lines = [line.strip() for line in extraction_result.split('\n') if '|' in line]

        for memory_line in memory_lines:
            try:
                parts = memory_line.split('|', 1)
                if len(parts) == 2:
                    category, summary = parts[0].strip(), parts[1].strip()
                    print(f"\n New {category} info detected: '{summary}'")
                    permission = input("Add to memory? (y/n): ").strip().lower()

                    if permission in ['y', 'yes']:
                        memory_doc = Document(page_content=f"[{category.upper()}] {summary}")
                        session_db.add_documents([memory_doc])
                        session_db.persist()
                        print(f" Added to session memory")
                    else:
                        print(" Skipped")
            except Exception as e:
                print(f"Error processing memory: {e}")
                continue
    except Exception as e:
        print(f"Memory extraction error: {e}")

def generate_opening_scene(memory_text):
    """Generate opening scene with error handling (FIX #2)"""
    try:
        k = 4
        try:
            rules_docs = rules_db.as_retriever(search_kwargs={"k": k}).get_relevant_documents(memory_text)
        except Exception as e:
            print(f"Warning: Rules DB query failed: {e}")
            rules_docs = []
        
        try:
            lore_docs = lore_db.as_retriever(search_kwargs={"k": k}).get_relevant_documents(memory_text)
        except Exception as e:
            print(f"Warning: Lore DB query failed: {e}")
            lore_docs = []
        
        try:
            session_docs = session_db.as_retriever(search_kwargs={"k": k*2}).get_relevant_documents(memory_text)
        except Exception as e:
            print(f"Warning: Session DB query failed: {e}")
            session_docs = []

        context = (
            "--- Session Memory ---\n" + "\n".join(d.page_content for d in session_docs) + "\n\n"
            "--- Rules Context ---\n" + "\n".join(d.page_content for d in rules_docs) + "\n\n"
            "--- Lore Context ---\n" + "\n".join(d.page_content for d in lore_docs)
        )
        
        opening_scene = opening_llm_chain.run(context=context, player_info=memory_text)
        return opening_scene
    except Exception as e:
        print(f"Opening scene generation error: {e}")
        return "The adventure begins, but the details are hazy. What would you like to do?"

if __name__ == "__main__":
    print("AI Dungeon Master CLI")
    print("Commands: 'rec' (record audio), 'add <text>' (add to session memory), 'start' (generate opening scene), 'quit'")
    samplerate = 16000
    opening_scene_generated = False

    while True:
        command = input("\nEnter command: ").strip()

        if command.lower() == 'quit':
            break

        elif command.lower().startswith('add '):
            memory_text = command[4:].strip()
            if memory_text:
                try:
                    session_db.add_documents([Document(page_content=memory_text)])
                    session_db.persist()
                    print(f"INFO: Added to session memory: '{memory_text}'")
                except Exception as e:
                    print(f"Error adding to memory: {e}")
            else:
                print("ERROR: Cannot add empty memory.")

        elif command.lower() == 'start':
            if opening_scene_generated:
                confirm = input("Opening scene already generated. Generate new one? (y/n): ").strip().lower()
                if confirm not in ['y', 'yes']:
                    continue
            
            try:
                all_docs = session_db.get()
                if all_docs and all_docs.get('documents'):
                    player_info = []
                    for doc in all_docs['documents'][:10]:
                        if is_player_character_fact(doc):
                            player_info.append(doc)
                    
                    if player_info:
                        combined_info = "\n".join(player_info)
                        opening_scene = generate_opening_scene(combined_info)
                        print("\n[DM Opening Scene]\n", opening_scene)
                        speak_text(opening_scene)
                        if opening_scene:
                            extract_and_process_memories(combined_info, opening_scene)
                        opening_scene_generated = True
                    else:
                        print("No player character information found. Use 'add <character info>' first.")
                else:
                    print("No session memory found. Use 'add <character info>' first.")
            except Exception as e:
                print(f"Error generating opening scene: {e}")

        elif command.lower() == 'rec':
            audio_chunks = []
            def audio_callback(indata, frames, time, status):
                if status:
                    print(status, file=sys.stderr)
                audio_chunks.append(indata.copy())

            try:
                stream = sd.InputStream(callback=audio_callback, samplerate=samplerate, channels=1, dtype='float32')
                with stream:
                    print("🔴 Recording... Press Enter to stop.")
                    input()

                print("Recording stopped. Processing...")
                recording = np.concatenate(audio_chunks, axis=0)
                temp_audio_path = None
                transcript = ""
                response = ""
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                        sf.write(tmp_file.name, recording, samplerate)
                        temp_audio_path = tmp_file.name
                    transcript, response = process_audio(temp_audio_path)
                    print("\n[Player Transcript]\n", transcript)
                    print("\n[DM Response]\n", response)
                    if transcript and response:
                        extract_and_process_memories(transcript, response)
                finally:
                    if temp_audio_path and os.path.exists(temp_audio_path):
                        os.unlink(temp_audio_path)
                
                if response:
                    speak_text(response)
            except Exception as e:
                print(f"Recording error: {e}")
        else:
            print("Unknown command. Please use 'rec', 'add <text>', 'start', or 'quit'.")
