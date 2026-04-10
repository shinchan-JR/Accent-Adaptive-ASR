import gradio as gr
from main_model import predict_from_audio

with gr.Blocks(css="""
#container {
    max-width: 700px;
    margin: auto;
    padding-top: 40px;
    text-align: center;
}

.gr-button {
    border-radius: 8px !important;
    font-weight: 500;
}

#submit-btn {
    background-color: #4f46e5 !important;
    color: white !important;
}

#clear-btn {
    background-color: #e5e7eb !important;
    color: black !important;
}
""") as ui:

    with gr.Column(elem_id="container"):

        gr.Markdown(
            """
            <h1 style='text-align: center;'>🎙️ Accent Adaptive Smart ASR</h1>
            <p style='text-align: center;'>Upload or record audio to analyze accent and transcription</p>
            """
        )

        audio_input = gr.Audio(
            sources=["microphone"],
            type="filepath",
            label="🎤 Record Audio"
        )

        with gr.Row():
            submit_btn = gr.Button("🚀 Submit", elem_id="submit-btn")
            clear_btn = gr.Button("🧹 Clear", elem_id="clear-btn")

        detected_accent = gr.Textbox(label="🧠 Detected Accent")
        asr_output = gr.Textbox(label="📝 ASR Output")
        corrected_text = gr.Textbox(label="✅ Corrected Text")

        submit_btn.click(
            fn=predict_from_audio,
            inputs=audio_input,
            outputs=[detected_accent, asr_output, corrected_text]
        )

        clear_btn.click(
            fn=lambda: ("", "", "", None),
            inputs=[],
            outputs=[detected_accent, asr_output, corrected_text, audio_input]
        )

ui.launch()