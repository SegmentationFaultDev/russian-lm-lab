import gradio as gr

from .api import Prompt, complete


def run(text, model):
    return complete(Prompt(text=text, model=model))


with gr.Blocks(title="Russian LM Lab") as demo:
    gr.Markdown(
        "# Russian LM Lab\nTiny GPT from scratch vs Qwen base vs Qwen + LoRA. Research pilot, not a production assistant."
    )
    model = gr.Radio(["mini", "base", "lora"], value="mini", label="Model")
    text = gr.Textbox(label="Prompt", value="Объясни, что такое база данных.")
    output = gr.Textbox(label="Generated continuation", lines=5, max_lines=10)
    gr.Button("Generate", variant="primary").click(run, [text, model], output)
    gr.Examples(
        [
            "Объясни, что такое база данных.",
            "Назови три способа сортировки.",
            "Как подготовиться к собеседованию?",
        ],
        text,
    )
    gr.Markdown(
        "Small-data experiment. Outputs may be incomplete or incorrect. No factual reliability claim."
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)
