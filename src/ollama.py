# -*- coding: utf-8 -*-
"""
Module for handling communication with a local Ollama model.

@author: WuYun
Created on Thu Jul 31 14:37:18 2025
"""

import requests
import json
import threading
import logging

class OllamaChatbot:
    """Handles communication with a local Ollama model."""
    def __init__(self, model="llama3", system_prompt="You are a helpful assistant."):
        self.model = model
        self.conversation_history = []
        self.is_responding = False
        
        # Add the initial system prompt
        if system_prompt:
            self.add_message("system", system_prompt)
    
    def add_message(self, role, content):
        """Adds a message to the conversation history."""
        self.conversation_history.append({
            "role": role,  # "system", "user", or "assistant"
            "content": content
        })
    
    def generate_streaming_response(self, user_input, stream_callback=None, done_callback=None):
        """Generates a streaming AI response."""
        self.add_message("user", user_input)
        self.is_responding = True
        full_response = ""
        
        try:
            # Create a streaming request to the Ollama API
            response = requests.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": self.model,
                    "messages": self.conversation_history,
                    "stream": True
                },
                stream=True,
                timeout=1800  # 30-minute timeout for the request
            )
            
            # Process the streaming response
            if response.status_code == 200:
                for line in response.iter_lines():
                    if not self.is_responding: # Check if stop was requested
                        break
                    if line:
                        decoded_line = line.decode('utf-8').strip()
                        if decoded_line:
                            try:
                                data = json.loads(decoded_line)
                                if "message" in data and "content" in data["message"]:
                                    token = data["message"]["content"]
                                    full_response += token
                                    if stream_callback:
                                        stream_callback(token)
                            except json.JSONDecodeError:
                                logging.warning(f"Invalid JSON received: {decoded_line}")
            else:
                error_text = f"Request failed with status code: {response.status_code}\n{response.text}"
                full_response = error_text
                if stream_callback:
                    stream_callback(error_text)
            
        except requests.exceptions.RequestException as e:
            error_msg = f"API request failed: {str(e)}"
            full_response = error_msg
            if stream_callback:
                stream_callback(error_msg)
        finally:
            # Add the complete assistant response (or error) to history
            if full_response:
                self.add_message("assistant", full_response)
            self.is_responding = False
            if done_callback:
                done_callback()
    
    def generate_async_stream(self, user_input, stream_callback, done_callback):
        """Generates a streaming response in a separate thread to keep the GUI responsive."""
        thread = threading.Thread(
            target=self.generate_streaming_response,
            args=(user_input, stream_callback, done_callback)
        )
        thread.daemon = True
        thread.start()

    def stop_generation(self):
        """Stops the ongoing stream generation."""
        self.is_responding = False