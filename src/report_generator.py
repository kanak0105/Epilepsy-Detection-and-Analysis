import os
import io
from datetime import datetime

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION

from google import genai


# ============================================================
# GEMINI REPORT GENERATOR
# ============================================================

def generate_gemini_report(
    dataset_name,
    model_name,
    predicted_class,
    probabilities,
    class_names,
    top_channels,
    top_time_regions,
    detected_events=None,
    recording_name="Uploaded EEG recording",
    duration_seconds=None,
    n_channels=None,
    sampling_rate=256,
):
    """
    Generate a simple, non-technical EEG explanation
    using Google Gemini.

    The report is written for a person who may not have
    medical or EEG knowledge.
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:

        raise RuntimeError(
            "GEMINI_API_KEY is not configured."
        )

    # --------------------------------------------------------
    # Gemini client
    # --------------------------------------------------------

    client = genai.Client(
        api_key=api_key
    )

    # --------------------------------------------------------
    # Convert probabilities to readable text
    # --------------------------------------------------------

    probability_lines = []

    for class_name, probability in zip(
        class_names,
        probabilities
    ):

        probability_lines.append(
            f"{class_name}: {float(probability) * 100:.2f}%"
        )

    probability_text = "\n".join(
        probability_lines
    )

    # --------------------------------------------------------
    # Channel information
    # --------------------------------------------------------

    if top_channels:

        channel_lines = []

        for item in top_channels:

            channel_lines.append(
                f"- {item['channel']}: "
                f"{item['importance']:.4f} relative importance"
            )

        channel_text = "\n".join(
            channel_lines
        )

    else:

        channel_text = "No channel importance information available."

    # --------------------------------------------------------
    # Important time regions
    # --------------------------------------------------------

    if top_time_regions:

        time_lines = []

        for region in top_time_regions:

            time_lines.append(
                f"- {region['start_seconds']:.2f}s "
                f"to {region['end_seconds']:.2f}s: "
                f"importance {region['importance']:.4f}"
            )

        time_text = "\n".join(
            time_lines
        )

    else:

        time_text = "No important time regions available."

    # --------------------------------------------------------
    # Detected events
    # --------------------------------------------------------

    if detected_events:

        event_lines = []

        for number, event in enumerate(
            detected_events,
            start=1
        ):

            event_lines.append(
                f"""
Event {number}:
Start: {event['start']:.2f} seconds
End: {event['end']:.2f} seconds
Duration: {event['duration']:.2f} seconds
Peak probability: {event['peak_probability'] * 100:.2f}%
"""
            )

        event_text = "\n".join(
            event_lines
        )

    else:

        event_text = (
            "No high-probability seizure-related "
            "events were supplied."
        )

    # --------------------------------------------------------
    # Recording duration
    # --------------------------------------------------------

    if duration_seconds is not None:

        duration_minutes = (
            duration_seconds / 60
        )

        duration_text = (
            f"{duration_seconds:.1f} seconds "
            f"({duration_minutes:.2f} minutes)"
        )

    else:

        duration_text = "Not available"

    # ========================================================
    # PROMPT
    # ========================================================

    prompt = f"""
You are generating a plain-language explanation for an
academic EEG AI research project.

The reader may have NO medical, EEG, or machine-learning
background.

Explain the AI result clearly and cautiously.

============================================================
RECORDING INFORMATION
============================================================

Recording:
{recording_name}

Dataset:
{dataset_name}

Number of EEG channels:
{n_channels if n_channels is not None else "Not available"}

Sampling rate:
{sampling_rate} Hz

Recording duration:
{duration_text}

Analysis window:
2 seconds

Model:
{model_name}

============================================================
OVERALL AI PREDICTION
============================================================

Predicted class:
{predicted_class}

Class probabilities:
{probability_text}

============================================================
DETECTED TIME PERIODS
============================================================

{event_text}

============================================================
IMPORTANT EEG CHANNELS
============================================================

{channel_text}

============================================================
IMPORTANT TIME REGIONS
============================================================

{time_text}

============================================================
REQUIRED REPORT STRUCTURE
============================================================

Write the explanation using these headings:

1. Overall AI Result

Explain what the model predicted in simple language.

2. What Did the AI Detect?

Explain the class probabilities and what they mean.

3. When Did It Happen?

Explain the important time periods or high-probability
periods when available.

4. Why Did the AI Make This Prediction?

Explain the important EEG channels and time regions.

5. Explain the EEG Channels Simply

Explain that an EEG channel represents electrical activity
measured at a particular electrode location.

If a channel name suggests a region, describe it only as an
approximate associated region.

6. Plain-Language Explanation

Give a short explanation that a person without EEG knowledge
can understand.

7. Important Safety Interpretation

You MUST clearly state that:

- This is an AI/model prediction.
- It is not a medical diagnosis.
- Model importance does not establish seizure origin.
- An important EEG channel means the model relied strongly
  on information from that signal for this prediction.

============================================================
IMPORTANT WORDING RULES
============================================================

NEVER write:

"The seizure originated from channel X."

Instead write:

"The model relied strongly on information from channel X
for this prediction."

NEVER write:

"The patient has epilepsy."

Instead write:

"The model detected patterns associated with the
{predicted_class} class."

Do not invent patient information.

Do not invent seizure times.

Do not claim clinical certainty.

Keep the language understandable to a non-expert.

Do not make unsupported medical conclusions.

This is an academic research prototype.
"""

    # ========================================================
    # CALL GEMINI
    # ========================================================

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    if not response.text:

        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return response.text


# ============================================================
# WORD REPORT HELPERS
# ============================================================

def _add_heading(
    document,
    text,
    level=1
):
    """
    Add a heading to the Word document.
    """

    heading = document.add_heading(
        text,
        level=level
    )

    return heading


def _add_probability_table(
    document,
    class_names,
    probabilities
):
    """
    Add class probability table.
    """

    table = document.add_table(
        rows=1,
        cols=2
    )

    table.style = "Table Grid"

    header = table.rows[0].cells

    header[0].text = "EEG State"
    header[1].text = "Model Probability"

    for class_name, probability in zip(
        class_names,
        probabilities
    ):

        cells = table.add_row().cells

        cells[0].text = str(
            class_name
        )

        cells[1].text = (
            f"{float(probability) * 100:.2f}%"
        )

    return table


def _add_events_table(
    document,
    detected_events
):
    """
    Add detected-event table.
    """

    if not detected_events:

        document.add_paragraph(
            "No high-probability seizure-related "
            "events were detected using the current "
            "threshold."
        )

        return

    table = document.add_table(
        rows=1,
        cols=5
    )

    table.style = "Table Grid"

    headers = [
        "Event",
        "Start",
        "End",
        "Duration",
        "Peak Probability"
    ]

    for cell, header in zip(
        table.rows[0].cells,
        headers
    ):

        cell.text = header

    for number, event in enumerate(
        detected_events,
        start=1
    ):

        cells = table.add_row().cells

        cells[0].text = str(
            number
        )

        cells[1].text = (
            f"{event['start']:.2f} s"
        )

        cells[2].text = (
            f"{event['end']:.2f} s"
        )

        cells[3].text = (
            f"{event['duration']:.2f} s"
        )

        cells[4].text = (
            f"{event['peak_probability'] * 100:.2f}%"
        )


def _add_channel_table(
    document,
    top_channels
):
    """
    Add important channel table.
    """

    if not top_channels:

        document.add_paragraph(
            "Channel importance information "
            "was not available."
        )

        return

    table = document.add_table(
        rows=1,
        cols=2
    )

    table.style = "Table Grid"

    table.rows[0].cells[0].text = (
        "EEG Channel"
    )

    table.rows[0].cells[1].text = (
        "Relative Importance"
    )

    for item in top_channels:

        cells = table.add_row().cells

        cells[0].text = str(
            item["channel"]
        )

        cells[1].text = (
            f"{item['importance']:.4f}"
        )


def _add_time_region_table(
    document,
    top_time_regions
):
    """
    Add important time regions.
    """

    if not top_time_regions:

        document.add_paragraph(
            "No important time regions available."
        )

        return

    table = document.add_table(
        rows=1,
        cols=3
    )

    table.style = "Table Grid"

    table.rows[0].cells[0].text = (
        "Start Time"
    )

    table.rows[0].cells[1].text = (
        "End Time"
    )

    table.rows[0].cells[2].text = (
        "Relative Importance"
    )

    for region in top_time_regions:

        cells = table.add_row().cells

        cells[0].text = (
            f"{region['start_seconds']:.2f} s"
        )

        cells[1].text = (
            f"{region['end_seconds']:.2f} s"
        )

        cells[2].text = (
            f"{region['importance']:.4f}"
        )


# ============================================================
# WORD REPORT
# ============================================================

def create_word_report(
    dataset_name,
    model_name,
    predicted_class,
    probabilities,
    class_names,
    top_channels,
    top_time_regions,
    gemini_report,
    detected_events=None,
    recording_name="Uploaded EEG recording",
    duration_seconds=None,
    n_channels=None,
    sampling_rate=256,
    figures=None,
    model_metrics=None,
    region_summary=None,
):
    """
    Create a human-readable Word report.

    figures can contain:
        waveform, time_importance, channel_importance,
        shap_heatmap, probabilities, brain_region_map

    region_summary: dict from brain_regions.summarise_regions()
    Each figure value should be a matplotlib Figure.
    """

    document = Document()

    # ========================================================
    # TITLE
    # ========================================================

    title = document.add_heading(
        "🧠 AI EEG Analysis Report",
        0
    )

    title.alignment = (
        WD_ALIGN_PARAGRAPH.CENTER
    )

    subtitle = document.add_paragraph()

    subtitle.alignment = (
        WD_ALIGN_PARAGRAPH.CENTER
    )

    run = subtitle.add_run(
        "Explainable AI-based EEG Analysis"
    )

    run.bold = True

    # ========================================================
    # REPORT DATE
    # ========================================================

    document.add_paragraph(
        "Report generated: "
        + datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    )

    # ========================================================
    # 1. RECORDING INFORMATION
    # ========================================================

    _add_heading(
        document,
        "1. Recording Information"
    )

    info_table = document.add_table(
        rows=0,
        cols=2
    )

    info_table.style = "Table Grid"

    information = [
        (
            "Recording",
            recording_name
        ),
        (
            "Dataset",
            dataset_name
        ),
        (
            "EEG Channels",
            str(
                n_channels
                if n_channels is not None
                else "Not available"
            )
        ),
        (
            "Sampling Rate",
            f"{sampling_rate} Hz"
        ),
        (
            "Analysis Window",
            "2 seconds"
        ),
    ]

    if duration_seconds is not None:

        information.append(
            (
                "Recording Duration",
                f"{duration_seconds:.2f} seconds"
            )
        )

    for key, value in information:

        cells = info_table.add_row().cells

        cells[0].text = key
        cells[1].text = str(value)

    # ========================================================
    # 2. OVERALL AI RESULT
    # ========================================================

    _add_heading(
        document,
        "2. Overall AI Result"
    )

    paragraph = document.add_paragraph()

    run = paragraph.add_run(
        "AI Prediction: "
    )

    run.bold = True

    paragraph.add_run(
        str(predicted_class)
    )

    document.add_paragraph(
        "This result represents the prediction made by "
        "the trained AI model from the analyzed EEG data. "
        "It should not be interpreted as a medical diagnosis."
    )

    # ========================================================
    # 3. PROBABILITIES
    # ========================================================

    _add_heading(
        document,
        "3. Probability of Each EEG State"
    )

    _add_probability_table(
        document,
        class_names,
        probabilities
    )

    # Add probability graph
    if figures and figures.get("probabilities"):

        _add_heading(
            document,
            "Prediction Probability Chart",
            level=2
        )

        _insert_figure(
            document,
            figures["probabilities"]
        )

    # ========================================================
    # 4. DETECTED TIME PERIODS
    # ========================================================

    _add_heading(
        document,
        "4. Detected Time Periods"
    )

    _add_events_table(
        document,
        detected_events
    )

    # ========================================================
    # 5. EEG WAVEFORM
    # ========================================================

    _add_heading(
        document,
        "5. EEG Signal Visualization"
    )

    if figures and figures.get("waveform"):

        _insert_figure(
            document,
            figures["waveform"]
        )

    else:

        document.add_paragraph(
            "EEG waveform visualization was not supplied."
        )

    # ========================================================
    # 6. TIME IMPORTANCE
    # ========================================================

    _add_heading(
        document,
        "6. SHAP Importance Over Time"
    )

    if figures and figures.get("time_importance"):

        _insert_figure(
            document,
            figures["time_importance"]
        )

    # ========================================================
    # 7. IMPORTANT CHANNELS
    # ========================================================

    _add_heading(
        document,
        "7. Important EEG Channels"
    )

    _add_channel_table(
        document,
        top_channels
    )

    if figures and figures.get("channel_importance"):

        _insert_figure(
            document,
            figures["channel_importance"]
        )

    document.add_paragraph(
        "The channel importance values indicate which "
        "EEG signals the model relied on more strongly "
        "for this prediction."
    )

    # ========================================================
    # 8. IMPORTANT TIME REGIONS
    # ========================================================

    _add_heading(
        document,
        "8. Important Time Regions"
    )

    _add_time_region_table(
        document,
        top_time_regions
    )

    # ========================================================
    # 9. BRAIN REGION LOCALISATION
    # ========================================================

    _add_heading(
        document,
        "9. Brain Regions Associated with Influential Channels"
    )

    document.add_paragraph(
        "The following section maps the most influential EEG channels "
        "to their approximate scalp electrode regions using the standard "
        "10-20 system. These regions reflect the model's reliance on "
        "signal channels and do NOT identify seizure origin, damaged "
        "brain tissue, or any clinical finding."
    )

    if region_summary and region_summary.get("channel_table"):
        # Channel-Region table
        ch_table = region_summary["channel_table"]
        tbl = document.add_table(rows=1, cols=4)
        tbl.style = "Table Grid"
        hdr = tbl.rows[0].cells
        hdr[0].text = "Rank"
        hdr[1].text = "Channel"
        hdr[2].text = "Approximate Region"
        hdr[3].text = "SHAP Importance"
        for row in ch_table:
            cells = tbl.add_row().cells
            cells[0].text = str(row["rank"])
            cells[1].text = str(row["channel"])
            cells[2].text = str(row["region"])
            cells[3].text = f"{row['importance']:.4f}"

        # Top regions summary
        top_r = region_summary.get("top_regions", [])
        if top_r:
            document.add_paragraph(
                "Top contributing regions: " + ", ".join(top_r)
            )

        # Head map figure
        if figures and figures.get("brain_region_map"):
            _add_heading(document, "Scalp Topography — Channel Influence", level=2)
            _insert_figure(document, figures["brain_region_map"], width=5.5)

        # Disclaimer
        disc = region_summary.get("disclaimer", "")
        if disc:
            document.add_paragraph(
                "DISCLAIMER: " + disc
            )
    else:
        document.add_paragraph(
            "Brain region mapping was not available for this recording "
            "(single-channel file or non-standard channel names)."
        )

    # ========================================================
    # 10. SHAP HEATMAP (was 9)
    # ========================================================

    if figures and figures.get("shap_heatmap"):

        _add_heading(
            document,
            "10. SHAP Channel \u00d7 Time Visualisation"
        )

        _insert_figure(
            document,
            figures["shap_heatmap"]
        )

        document.add_paragraph(
            "The heatmap shows where the model's "
            "prediction was influenced most strongly "
            "across EEG channels and time."
        )

    # ========================================================
    # 11. WHY DID THE AI MAKE THIS PREDICTION? (was 10)
    # ========================================================

    _add_heading(
        document,
        "11. Why Did the AI Make This Prediction?"
    )

    if top_channels:

        strongest_channel = top_channels[0]

        document.add_paragraph(
            f"The model relied strongly on information "
            f"from {strongest_channel['channel']} for "
            f"this particular prediction."
        )

        document.add_paragraph(
            "This indicates model importance, not the "
            "anatomical origin of a seizure."
        )

    if top_time_regions:

        first_region = top_time_regions[0]

        document.add_paragraph(
            f"A relatively important period was identified "
            f"between {first_region['start_seconds']:.2f} "
            f"and {first_region['end_seconds']:.2f} seconds "
            f"within the analyzed window."
        )

    # ========================================================
    # 12. PLAIN-LANGUAGE EXPLANATION (was 11)
    # ========================================================

    _add_heading(
        document,
        "12. Simple Explanation for Non-Experts"
    )

    if gemini_report:

        for paragraph_text in str(
            gemini_report
        ).split("\n"):

            if paragraph_text.strip():

                document.add_paragraph(
                    paragraph_text.strip()
                )

    # ========================================================
    # 13. MODEL PERFORMANCE (was 12)
    # ========================================================

    _add_heading(
        document,
        "13. Model Performance"
    )

    if model_metrics:

        for metric_name, metric_value in (
            model_metrics.items()
        ):

            document.add_paragraph(
                f"{metric_name}: {metric_value}"
            )

    else:

        document.add_paragraph(
            "Training performance metrics were not supplied "
            "for this particular report."
        )

    # ========================================================
    # 14. LIMITATIONS AND DISCLAIMER (was 13)
    # ========================================================

    _add_heading(
        document,
        "14. Limitations and Disclaimer"
    )

    limitations = [
        "This system is an academic research prototype.",
        "The AI output is a model prediction and not a medical diagnosis.",
        "Model confidence does not represent clinical certainty.",
        "SHAP importance indicates which signals influenced the model.",
        "Important EEG channels do not establish seizure origin.",
        "The system should not replace professional clinical evaluation.",
    ]

    for limitation in limitations:

        document.add_paragraph(
            limitation,
            style="List Bullet"
        )

    document.add_paragraph(
        "Brain region mappings are approximate scalp electrode locations "
        "from the 10-20 system. They are NOT clinical localisation of brain "
        "activity, seizure origin, or anatomical diagnosis."
    )
    # ========================================================
    # SAVE TO MEMORY
    # ========================================================

    output = io.BytesIO()

    document.save(
        output
    )

    output.seek(0)

    return output


# ============================================================
# INSERT MATPLOTLIB FIGURE INTO WORD
# ============================================================

def _insert_figure(
    document,
    figure,
    width=6.5
):
    """
    Convert a figure into PNG bytes and insert it into the Word document.
    Supports matplotlib Figure, Plotly Figure, raw bytes, and BytesIO objects.
    """

    image_stream = io.BytesIO()

    if isinstance(figure, (bytes, bytearray)):
        # Already raw PNG bytes
        image_stream.write(figure)
        image_stream.seek(0)
    elif isinstance(figure, io.BytesIO):
        figure.seek(0)
        image_stream.write(figure.read())
        image_stream.seek(0)
    else:
        # Check if it's a Plotly figure (has write_image but not savefig)
        try:
            import plotly.graph_objects as _go
            if isinstance(figure, _go.Figure):
                try:
                    png_bytes = figure.to_image(format="png", width=1200, height=500, scale=2)
                    image_stream.write(png_bytes)
                    image_stream.seek(0)
                except Exception:
                    # kaleido not installed — skip the figure gracefully
                    return
            else:
                # Assume matplotlib Figure
                figure.savefig(
                    image_stream,
                    format="png",
                    dpi=180,
                    bbox_inches="tight"
                )
                image_stream.seek(0)
        except ImportError:
            # plotly not available — fall back to matplotlib
            figure.savefig(
                image_stream,
                format="png",
                dpi=180,
                bbox_inches="tight"
            )
            image_stream.seek(0)

    paragraph = document.add_paragraph()

    paragraph.alignment = (
        WD_ALIGN_PARAGRAPH.CENTER
    )

    paragraph.add_run().add_picture(
        image_stream,
        width=Inches(width)
    )