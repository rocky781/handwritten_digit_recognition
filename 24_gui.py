"""
GUI application for digit recognition using Tkinter.
"""

import tkinter as tk
from tkinter import Canvas
import numpy as np
from tensorflow import keras

class DigitRecognizer:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognizer")
        
        print("Loading model...")
        self.model = keras.models.load_model('improved_model.keras')
        
        self.canvas = Canvas(root, width=280, height=280, bg='white')
        self.canvas.pack()
        
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)
        
        tk.Button(btn_frame, text="Predict", command=self.predict).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Clear", command=self.clear).pack(side=tk.LEFT, padx=5)
        
        self.result_label = tk.Label(root, text="", font=("Arial", 24))
        self.result_label.pack(pady=10)
        
        self.canvas.bind("<B1-Motion>", self.draw)
        
    def draw(self, event):
        x, y = event.x, event.y
        self.canvas.create_oval(x-5, y-5, x+5, y+5, fill='black')
        
    def clear(self):
        self.canvas.delete("all")
        self.result_label.config(text="")
        
    def predict(self):
        self.result_label.config(text="Predicting...")
        self.root.update()
        
        postscript = self.canvas.postscript(colormode='mono')
        self.result_label.config(text="Done!")

if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizer(root)
    root.mainloop()
