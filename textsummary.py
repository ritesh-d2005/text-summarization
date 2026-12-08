import torch
import gradio as gr
from transformers import pipeline

text_summary = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

def summary(input_text):
    try:
        output = text_summary(input_text, truncation=True)
        print(output)
        return output[0]['summary_text']

    except Exception as e:
        print("ERROR:", repr(e))
        raise
gr.close_all()
demo=gr.Interface(fn=summary,inputs="text",outputs="text")
demo.launch()
