"""STR Leaderboard: the TysirAI scene text recognition board.

Reads the published results (`tysirai/STR-Leaderboard-results`): the live board or a snapshot.
The editions are listed when the page opens, so a new snapshot appears without a change of
this code. The Space runs no model.

Built on: gradio, pandas, huggingface_hub.
"""

from __future__ import annotations

import board_data as data
import gradio as gr
import pandas as pd

REPO_URL = "https://github.com/tysirai/tysirai"
REQUEST_URL = f"{REPO_URL}/issues/new?template=request-model.yml"
RESULTS_URL = f"https://huggingface.co/datasets/{data.RESULTS_REPO}"

INTRO = f"""
# STR Leaderboard

Scene text recognition models evaluated by [TysirAI]({REPO_URL}) on one protocol,
`str/benchmark@v1`: 18 test sets (the classic suite, three harder real-world sets and the
Union14M-Benchmark). Every row is a published model at a pinned version, run by us from its
model card; every number comes from the [published results and predictions]({RESULTS_URL}).
"""

ABOUT = f"""
## How the board is made

1. **Protocol.** `str/benchmark@v1`: word accuracy after lowercasing and keeping only `a-z0-9`,
   and 1 - NED on the same strings. Images are fed as stored and resized by each model.
2. **Rows.** Each row is a model of the `tysirai` organization at a pinned version. Its run must
   use exactly the published files of that version, the protocol with the same content, and
   every sample of every test set.
3. **Ranking.** The unweighted mean word accuracy over the 17 averaged test sets
   (`incomplete-ori` is reported but not averaged). Classic, Harder and Union14M are the
   unweighted means of their groups.
4. **Cost.** Parameters, size of the weights, and FLOPs of one forward pass on one image,
   counted by `torch.utils.flop_counter`.
5. **Predictions.** Published for every row, without labels: the labels belong to the
   datasets. With a local copy of a dataset, anyone can score them again.
6. **Editions.** `live` is the main branch of the results. A snapshot (`2026.1`, ...) is a tag:
   it fixes the models, the runs and the predictions, and it is what should be cited.

## Request a model

Open a [model request]({REQUEST_URL}) on GitHub. We port the model, check it against the
original code, publish it in the organization and evaluate it; there are no self-reported
results.
"""


def leaderboard(edition: str, every_dataset: bool) -> tuple[gr.Dataframe, str]:
    board, rows = data.load(edition)
    headers, types, values = data.table(board, rows, every_dataset)
    frame = gr.Dataframe(
        value=pd.DataFrame(values, columns=headers), datatype=types, interactive=False
    )
    return frame, data.summary(board, rows, edition)


def per_dataset(edition: str, dataset: str | None) -> tuple[gr.Dropdown, gr.Dataframe]:
    board, rows = data.load(edition)
    names = data.dataset_order(board, rows)
    dataset = dataset if dataset in names else names[0]
    headers, types, values = data.dataset_table(board, rows, dataset)
    frame = gr.Dataframe(
        value=pd.DataFrame(values, columns=headers), datatype=types, interactive=False
    )
    return gr.Dropdown(choices=names, value=dataset), frame


def analysis(edition: str, x: str, y: str) -> gr.ScatterPlot:
    _, rows = data.load(edition)
    frame = pd.DataFrame(data.points(rows, x, y), columns=["Model", x, y])
    return gr.ScatterPlot(
        value=frame, x=x, y=y, color="Model", tooltip=["Model", x, y], title=f"{y} vs {x}"
    )


def refresh(edition: str) -> gr.Dropdown:
    choices = data.list_editions()
    return gr.Dropdown(choices=choices, value=edition if edition in choices else data.LIVE)


with gr.Blocks(title="STR Leaderboard", fill_width=True) as demo:
    gr.Markdown(INTRO)
    edition = gr.Dropdown(choices=[data.LIVE], value=data.LIVE, label="Edition", interactive=True)
    with gr.Tabs():
        with gr.Tab("Leaderboard"):
            with gr.Row():
                caption = gr.Markdown()
                every = gr.Checkbox(label="Show every test set", value=False)
            board_table = gr.Dataframe(interactive=False)
        with gr.Tab("Per dataset"):
            dataset = gr.Dropdown(choices=[], label="Test set", interactive=True)
            dataset_view = gr.Dataframe(interactive=False)
        with gr.Tab("Analysis"):
            with gr.Row():
                x_axis = gr.Dropdown(list(data.X_AXES), value="Parameters (M)", label="X axis")
                y_axis = gr.Dropdown(
                    ["Average", *data.GROUP_TITLES.values()], value="Average", label="Y axis"
                )
            plot = gr.ScatterPlot()
        with gr.Tab("About"):
            gr.Markdown(ABOUT)

    show = [edition, every]
    demo.load(refresh, edition, edition).then(leaderboard, show, [board_table, caption]).then(
        per_dataset, [edition, dataset], [dataset, dataset_view]
    ).then(analysis, [edition, x_axis, y_axis], plot)
    edition.change(per_dataset, [edition, dataset], [dataset, dataset_view])
    dataset.input(per_dataset, [edition, dataset], [dataset, dataset_view])
    for control in show:
        control.change(leaderboard, show, [board_table, caption])
    for control in (edition, x_axis, y_axis):
        control.change(analysis, [edition, x_axis, y_axis], plot)

if __name__ == "__main__":
    demo.launch()
