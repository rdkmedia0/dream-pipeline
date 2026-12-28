# Dream Pipeline

Dream Pipeline turns ideas into short videos and publishes them on YouTube, one per number, on the days you set. You run it from a web page on your own computer, at a desk or on a phone.

It writes ideas and scripts with Ollama or Gemini, draws the pictures and renders the videos with ComfyUI, and uploads what you approve.

![The video list with a video open beside it](_pipeline/help/tales-light.webp)

> [!WARNING]
> There is no login. Anyone who can open the page can upload to your channel and spend your Gemini credit. Read [Staying safe](#staying-safe) before you open it to a network.

[![lint](https://github.com/rdkmedia0/dream-pipeline/actions/workflows/lint.yml/badge.svg)](https://github.com/rdkmedia0/dream-pipeline/actions/workflows/lint.yml)

## Find what you need

| You want to | Go to |
|---|---|
| Try it for the first time | [What you need](#what-you-need), then [Install](#install) |
| Make your first video | [Your first video](#your-first-video) |
| See what it can do | [What it does](#what-it-does) |
| Look up a setting | [Settings and options](#settings-and-options) |
| Change ports, folders or models | [Configuration](#configuration) |
| Solve a problem | [Questions and answers](#questions-and-answers) |
| Work on the code | [Development](#development) |

The tool has its own Help, under More. It explains every page step by step with pictures, and its search box finds any setting.

## What you need

| | Why | Needed? |
|---|---|---|
| Docker, or Python 3.12 or newer | Runs the tool | Yes |
| ComfyUI with a video workflow and its model files | Draws the pictures and renders the videos | Yes |
| An NVIDIA graphics card in the machine that runs ComfyUI | Rendering. Your video model says how much memory it needs | Yes |
| Ollama with a model that writes and one that sees pictures, or a Gemini API key | Writes ideas and scripts, and checks pictures. Gemini is billed per call | One of the two |
| A Google Cloud app file | Uploads and numbers from YouTube | Only for YouTube |

ComfyUI and Ollama can run on this computer or on another one in your network. The tool itself needs no graphics card.

## Install

### Choose a version

| | Lite | Complete, without models | Complete |
|---|---|---|---|
| Best when | You already run ComfyUI and Ollama | You have the model files already | You start from nothing |
| Starts | The tool | The tool, Ollama and ComfyUI | The same, and downloads the models |
| Graphics card | On the machine that runs ComfyUI | On this machine | On this machine |
| First download | About 250 MB | About 9.7 GB | About 62 GB |

### Lite

1. Download this repository and open a terminal in its folder.
2. Start it:

   ```bash
   docker compose pull
   docker compose up -d
   ```

3. Open http://127.0.0.1:8420.
4. Open More, then Settings, and type the addresses of ComfyUI and Ollama.

### Complete

1. Check that Docker can use the graphics card. It needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). On Windows, Docker Desktop also needs its WSL2 backend and an NVIDIA driver that supports WSL2.
2. Start it:

   ```bash
   ./run_complete.sh     # Linux, macOS
   run_complete.bat      # Windows
   ```

   The script tells the tool where Ollama and ComfyUI are. `docker compose --profile complete up -d` does the same without that, and you then type `http://ollama:11434` and `http://comfyui:8188` in Settings.

3. Wait for the models. They are downloaded once.
4. Check that Ollama sees the card. Without it, everything runs on the processor and is very slow:

   ```bash
   docker compose exec ollama nvidia-smi
   ```

5. Open http://127.0.0.1:8420.

To bring your own models, skip both downloads and put the files in `./ollama-data` and `./comfyui-data`:

```bash
docker compose --profile complete up -d --scale ollama-model-init=0 --scale comfyui-model-init=0
```

<details>
<summary>What the download is made of</summary>

| Part | Size |
|---|---|
| Dream Pipeline | 250 MB |
| Ollama | 3.1 GB |
| ComfyUI with CUDA | 6.3 GB |
| `gemma4:12b`, writes | 7.6 GB |
| `qwen3-vl:8b`, sees pictures | 6.1 GB |
| Video model | 23 GB |
| Text encoder | 13.2 GB |
| VAE and upscaler | about 2 GB |

Ollama and ComfyUI come from their own publishers ([`ollama/ollama`](https://hub.docker.com/r/ollama/ollama) and [`mmartial/comfyui-nvidia-docker`](https://github.com/mmartial/ComfyUI-Nvidia-Docker)), and the models from Ollama and Hugging Face. Each has its own licence, so none of them is in this repository or its image.

</details>

### Without Docker

```bash
./run_dream_pipeline.sh     # Linux, macOS
run_dream_pipeline.bat      # Windows
```

The first start installs the Python packages into a folder of your user account. Later starts open the tool directly.

### Update

```bash
docker compose pull
docker compose up -d
```

Wait until no video is rendering. Your projects and settings stay.

## Your first video

1. **Connect.** Open More, then Settings. The card at the top says what is missing. Click a row with a red dot to see what to do.

   ![Settings, with the connections and what each one needs](_pipeline/help/settings-light.webp)

2. **Make a project.** Click the first button on the left, then Manage projects, then New project. One project is one channel.

   ![New project](_pipeline/help/new-project-light.webp)

3. **Describe the channel.** Open More, then Creative. Fill in the genre, the looks and what every idea must have. Draft from a sentence writes a first version for you.

   ![The channel's part of Creative](_pipeline/help/creative-channel-light.webp)

4. **Get an idea.** Click Ideas, say how many, then Research & add ideas.

   ![Ideas, with its four sources](_pipeline/help/ideas-light.webp)

5. **Write the script.** Open the video in the list and click Write the script. Click any part to change it.

   ![A script as a timeline](_pipeline/help/script-light.webp)

6. **Render.** Click Render video. A card shows how far it is, and you can leave the page.

7. **Watch and approve.** Approve moves the video to Publish. Nothing is uploaded yet.

   ![The player, with Approve and Delete](_pipeline/help/player-light.webp)

8. **Upload.** On Publish, tick the video and click Upload. It goes public on its day. This step needs the YouTube connection, which Help explains under Settings.

   ![Publish, with a video ready to upload](_pipeline/help/publish-light.webp)

## What it does

### Ideas from four places

The web, the top videos on YouTube, one YouTube link, or your own best videos. You can also type your own.

![Top videos on YouTube, two of them ticked](_pipeline/help/top-videos-light.webp)

### Scripts you can edit part by part

A script is a timeline, a paragraph or a screenplay, because video models follow them differently. Rewrite asks for a new version and shows it beside yours, and you choose.

![The script now beside the new version](_pipeline/help/rewrite-light.webp)

### Pictures that guide the video

Depending on the workflow, a video starts from its script alone, from one picture, or from two or three. ComfyUI or Gemini draws them, or you use your own files.

![First, middle and last picture of a video](_pipeline/help/frames-light.webp)

### Your own ComfyUI workflows

The tool lists the video workflows saved in your ComfyUI, checks that their model files are there, and shows the settings worth changing. Each one says what it does.

![A workflow's Advanced settings](_pipeline/help/advanced-light.webp)

### Review and render again

Step through a video frame by frame and add a note where something is wrong. A new render can keep the same motion, so only your change differs. Earlier renders are kept, and you can go back to them.

### A schedule that runs itself

Each number has a day. Uploads go up private and YouTube makes them public at their time. Change a number and its day changes too.

![The schedule](_pipeline/help/publish-schedule-light.webp)

### Numbers that say what works

Stay rate, first 7 and 30 days, and daily views, with medians so one hit doesn't hide the rest. Compare by workflow and tag, or ask for an AI review.

![Numbers, with the cards and the daily views](_pipeline/help/numbers-light.webp)

### Ways to use it

- Run a daily channel from ideas to uploads.
- Look after a channel you already have, and bring in its videos and numbers.
- Write and render a batch overnight, then review it in the morning.
- Run several channels, each with its own rules, schedule and sign-in.
- Work without cloud services, using only ComfyUI and Ollama.
- Review and approve from a phone.

<img src="_pipeline/help/phone-video-light.webp" alt="A video's page on a phone" width="260">

## Settings and options

Settings are shared by every project. Creative and Publish belong to one project. Help lists every control on each page.

| Where | What you set |
|---|---|
| Settings, Connections | ComfyUI and Ollama addresses, the Gemini key with a monthly limit on pictures, the YouTube app file |
| Settings, AI services | Who writes, who checks pictures, who draws, the default model and workflow, learning from your top videos |
| Settings, Videos | How many earlier renders are kept, how long to wait for the graphics card |
| Settings, This tool | Colour, projects folder, reset |
| Creative, The channel | Genre, finding the joke first and which kinds, looks, what every idea must have |
| Creative, Video | Length, script format, picture size, default workflow and its Advanced settings, picture weights |
| Creative, Rules | Seven optional rules, up to 1000 words together |
| Publish, Channel | YouTube sign-in, and the only channel this project may upload to |
| Publish, Schedule | Days, time, time zone, which number goes out on which date, or privacy without a schedule |
| Publish, Video details | What each video is called, category, language, made for kids, AI label |
| Publish, Description | Footer, credit line, model in the credit, extra tags |
| A video's page | Title, idea, script, negative prompt, description, tags, workflow, pictures and their weights, Advanced |

### Keyboard

Click the player first.

| Key | Does |
|---|---|
| Space or K | Play or pause |
| Left, Right | One frame back or on |
| J, L | One second back or on |
| Up, Down | Previous or next video |
| N | Add a note |
| M | Sound on or off |
| F | Full screen |

In Help, press / to search.

## Configuration

Copy `.env.example` to `.env` and change what you need. Most people only set the two folders.

| Setting | Default | What it does |
|---|---|---|
| `DREAM_PIPELINE_DATA_DIR` | `./data` | Projects: videos, pictures and scripts |
| `DREAM_PIPELINE_STATE_DIR` | `./state` | Settings, and the encrypted Gemini key and YouTube sign-in |
| `WEB_UI_PORT` | `8420` | The tool's port on this machine |
| `DREAM_PIPELINE_ALLOWED_HOSTS` | empty | The only names the page may be opened under. See [Staying safe](#staying-safe) |

For Complete:

| Setting | What it does |
|---|---|
| `DREAM_PIPELINE_OLLAMA_DIR` | Where Ollama keeps its models |
| `DREAM_PIPELINE_COMFYUI_RUN_DIR`, `DREAM_PIPELINE_COMFYUI_DATA_DIR` | ComfyUI's program folder, and its models and output |
| `COMFYUI_PORT` | ComfyUI's port |
| `WANTED_UID`, `WANTED_GID` | The user that owns ComfyUI's files |
| `COMFYUI_CHECKPOINT_URL`, `COMFYUI_TEXT_ENCODER_URL` | Other model files to download |
| `OLLAMA_URL`, `COMFYUI_URL`, `CREATIVE_MODEL`, `VISION_MODEL` | Fills these settings in at the first start |

`docker-compose.yml` pulls `ghcr.io/rdkmedia0/dream-pipeline:latest`. Use a version tag from the releases to stay on one.

### Models that were tried

Notes from use with this tool, not a benchmark.

| Model | Job | Result |
|---|---|---|
| `gemma4:12b` | Writing, chat | Good. Follows the script format. In chat it sometimes describes a change without making it |
| `gemma4:E4B` | Writing | Weak, generic text |
| `qwen3-vl:8b` | Checking pictures | Good and consistent |
| `minicpm-v` | Checking pictures | Inconsistent from frame to frame |
| `minicpm` | Chat | Can't use tools, so it can only talk |
| `gemini-flash-latest` | Writing, chat | Better writing than the small local models. Billed |
| `gemini-3.1-flash-image` | Drawing pictures | Works. Billed. ComfyUI draws them for free |

## Staying safe

The tool has no user name or password. It listens on `127.0.0.1`, which only this computer can reach, and that is its only lock.

- Keep `127.0.0.1` in the `ports:` line of `docker-compose.yml`, and don't start the tool with `--host 0.0.0.0`. Either change opens it to every device on your network.
- To reach it from another computer, use an SSH tunnel, then open http://127.0.0.1:8420 there:

  ```bash
  ssh -L 8420:127.0.0.1:8420 user@the-machine-running-it
  ```

- A reverse proxy on the same machine works too. Whoever reaches the proxy has full control, so keep it inside your own network.
- The tool refuses changes sent by other websites open in your browser. Set `DREAM_PIPELINE_ALLOWED_HOSTS` to the names you type in the address bar to also refuse any other name.
- Back up the state folder and never share or commit it. Its secrets are encrypted, but someone who has both the folder and its key file can use your channel.
- Gemini, or a ComfyUI or Ollama address outside your network, receives your prompts, scripts and pictures.

If somebody else may have reached it:

1. Stop the tool.
2. Remove its access at [myaccount.google.com/permissions](https://myaccount.google.com/permissions). This ends every YouTube sign-in it has.
3. Replace the Gemini key in Google AI Studio.
4. Delete the old sign-ins: `_data/youtube/` in each project, and `youtube/test_token.json.enc` in the state folder.
5. Close the port, then start the tool again.

## Questions and answers

More are in Help, under Questions.

<details>
<summary>What does it cost?</summary>

The tool, ComfyUI and Ollama are free. Gemini is billed by Google for each call. Without a Gemini key nothing is billed.

</details>

<details>
<summary>Settings shows red dots. What now?</summary>

Click the row. It says what is wrong. Most often the address is wrong or the program isn't running. If ComfyUI runs on another machine, start it with `--listen`. From inside Docker, `127.0.0.1` is the container itself, so use the other machine's name, or `host.docker.internal` with Docker Desktop.

</details>

<details>
<summary>Why isn't my workflow in the list?</summary>

Save it in ComfyUI first. Then open Settings, Render with, and click Check again. Only workflows that make a video are listed.

</details>

<details>
<summary>The render ran out of GPU memory</summary>

The message names the settings that may help. They are on the video's page, under Advanced, in Memory. Lower one and render again.

</details>

<details>
<summary>Why do I have to sign in to YouTube every week?</summary>

Your Google app is still in Testing. In the Google Cloud console, open Audience and publish the app.

</details>

<details>
<summary>Can I edit a video in YouTube Studio?</summary>

Change its text in the tool, then click Update YouTube on its page. The next update from the tool replaces what you typed in Studio.

</details>

<details>
<summary>How does it search the web?</summary>

It asks Wikipedia, and reads DuckDuckGo's result page, with Bing as a second choice. Those pages aren't made for programs, so use it lightly. To use a paid search service, replace the two functions in `_pipeline/web_search_mcp.py`.

</details>

## Development

`_pipeline/` holds the application. It is a Python server from the standard library and one page with no build step.

| File | What it does |
|---|---|
| `web_ui.py` | The server, its routes and the page |
| `dream_step.py` | Projects, scripts, settings and jobs |
| `generate_dream.py`, `render_dream.py` | Pictures and videos through ComfyUI |
| `clip_ideas.py`, `jokes.py`, `script_formats.py` | Ideas from videos, jokes, script layouts |
| `comfy_catalog.py`, `comfy_wiring.py`, `convert_workflow_to_api.py` | Reads ComfyUI's workflows and fills them in |
| `vram_guard.py` | Frees the graphics card before a render |
| `gemini_text.py`, `gemini_image.py` | Gemini |
| `web_search_mcp.py` | Web search |
| `upload_dream.py`, `youtube_analytics.py` | Uploads and numbers |
| `secret_store.py` | Encrypts keys and sign-ins |
| `setup_installer.py`, `install_manifest.py` | Finds and installs what is missing |
| `golden_rules_sections.json` | The seven rules on Creative |
| `workflow_api_*.json` | The workflows that come with the tool |
| `help.html`, `help/`, `static/` | Help with its pictures, and the styles |

Projects are kept outside the repository, in the data folder. Each has a folder per video and a `_data/` folder with its scripts and list.

Run the tests:

```bash
python -m unittest discover -s tests
```

Publish an image, for maintainers:

```bash
./docker-publish.sh          # latest
./docker-publish.sh v1.2.0   # a version, and latest
```

## Project status and licence

This is a personal tool, built for my own channels and shared as it is. There is no support and no promise of updates. Issues and pull requests are welcome, but may not get an answer.

[MIT](LICENSE). Uploaded videos carry a credit line to this project, which you can switch off on Publish, under Description.
