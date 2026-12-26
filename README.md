# NeuralNetVis

Wrap your head around neural networks and watch machines learning: NeuralNetVis is a platform for visualizing and exploring neural networks in your browser. Built with [TensorFlow.js](https://github.com/tensorflow/tfjs) and [three.js](https://github.com/mrdoob/three.js).

**Live here: [https://neuralnetvis.app](https://neuralnetvis.app)**

![](screenshot.png)

## Performance

This is a prototype under development which is not yet optimized for mobile devices. It runs best on desktop browsers with WebGPU support (e.g. Chrome) which allows a direct data transfer on the GPU between the TensorFlow.js inference backend and the three.js rendering backend.

## Datasets

These datasets are available at the moment; most of them are smaller subsets of the original datasets to keep network load and memory usage reasonable.

| Name                                                                    | Description             | Task                 | Features | Train samples | Test samples |
| :---------------------------------------------------------------------- | :---------------------- | :------------------- | -------: | ------------: | -----------: |
| [MNIST](https://en.wikipedia.org/wiki/MNIST_database)                   | Handwritten digits      | Classification (10)  |  28x28x1 |        20,000 |        2,000 |
| [Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist)       | Clothing items          | Classification (10)  |  28x28x1 |        20,000 |        2,000 |
| [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)  | Drawings                |  Classification (50) |  28x28x1 |        20,000 |        2,000 |
| [CIFAR10](https://www.cs.toronto.edu/~kriz/cifar.html)                  | Colored images          | Classification (10)  |  32x32x3 |        18,000 |        1,800 |
| [CIFAR100](https://www.cs.toronto.edu/~kriz/cifar.html)                 | Colored images          | Classification (100) |  32x32x3 |        18,000 |        1,800 |
| [Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg)              | Predict fuel efficiency | Regression           |        9 |           314 |           50 |
| [California Housing](https://keras.io/api/datasets/california_housing/) | Predict housing prices  | Regression           |        8 |        16,512 |        4,128 |
| [IMDb](https://ai.stanford.edu/~amaas/data/sentiment/)                  | Sentiment analysis      | Classification (2)   |      200 |        25,000 |        5,000 |
| [Tweets](https://www.kaggle.com/datasets/kazanova/sentiment140)         | Next word prediction    | Next token (10,000)  |       32 |        20,000 |        5,000 |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)   | Next token prediction   | Next token (10,247)  |      256 |         2,000 |        1,000 |

## Models

The app comes with a pretrained model for each of the above-mentioned datasets. Other models:

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker): Detects coordinates of 21 landmarks for each hand which can be used for hand pose classifications with webcam input
- [MobileNetV2](https://keras.io/api/applications/mobilenet/#mobilenetv2-function): Google's MobileNetV2 for image classification, trained on ImageNet data (224x224x3)
- [TinyStories-3M](https://huggingface.co/roneneldan/TinyStories-3M): GPT-Neo model trained on TinyStories, converted with a smaller vocabulary (10,247 tokens)
- [GPT-2](https://huggingface.co/openai-community/gpt2): OpenAI's GPT-2 small (124M parameters) for next token prediction on any text you type (no dataset). The weights (548 MB) are loaded from Hugging Face (`model.safetensors`) and mapped to the tfjs model in the browser
- [LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M): Liquid AI's small chat model (354M parameters, short convolutions and grouped query attention) for chats in the text area (no dataset). The [4-bit weights](https://huggingface.co/LiquidAI/LFM2.5-350M-MLX-4bit) (222 MB, MLX format) are loaded from Hugging Face, mapped to the tfjs model in the browser and stay 4-bit on the GPU (custom WebGPU kernels, see `src/model/packed`; [LFM Open License](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/main/LICENSE))
- [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B): a larger model of the same family (1.7B parameters), also for chats in the text area, where it answers without thinking first. Needs WebGPU: the [4-bit weights](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) and the tokenizer (991 MB) are loaded from Hugging Face. Takes about 1.4 GB of GPU memory, up to 2.7 GB with the hidden layers, which is freed when the project is closed

### Model Import (experimental)

Custom pretrained models from Python Tensorflow can be imported in the _my models_ section. Notes:

- Only _LayersModel_ models are supported
- For Keras 3.x, use `model.save('model.keras')` to export the model
- To add a `.keras` model to the app (`public/models`), convert it to tfjs format with `pnpm convert-keras <model.keras> <outDir>`
- For Keras 2.x, use [tfjs-converter](https://github.com/tensorflow/tfjs/tree/master/tfjs-converter): `tfjs.converters.save_keras_model(model, './export/')`

## Terminal and Chat

[/terminal](https://neuralnetvis.app/terminal) is a minimal shell to explore the projects (`help` lists the commands). From there, `chat` opens [/chat](https://neuralnetvis.app/chat), a playground for a small LLM agent:

- Chat with LFM2.5-350M, which runs locally in your browser (requires WebGPU and about 0.8 GB of GPU memory, downloads 222 MB of 4-bit weights once)
- Or with [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B), a larger model that thinks before it answers, also in your browser (`/model LFM3-1.7B`, up to about 3.3 GB of GPU memory, downloads 991 MB once: [4-bit weights](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) and tokenizer)
- Or with any model of a local [Ollama](https://ollama.com) server: `/model` shows all models to pick one, `/model <name>` switches directly. Pick "Look for Ollama models" there first, your browser may ask for access to the local network. This is remembered once it worked
- Type `/` to see all commands. Their options are shown above the prompt: select with ↑/↓, pick with Enter, type to filter, close with Esc
- The model can call tools: the current time, Wikipedia, Python and files (`/tools`)
- It can also ask you a question while it works (`ask_user`): pick one of the suggested answers above the prompt or type your own. Off by default for LFM2.5-350M
- Facts come from [Wikipedia](https://en.wikipedia.org): the search query of a call is sent to it. Once you have attached files or mounted a folder, you are asked before each request (once, for this chat or no), until `/clear`. `/tools <name>` switches a tool off
- Python runs in a sandbox in your browser, without access to the network or your files (except for a folder that you mount): [Monty](https://github.com/pydantic/monty), an interpreter for a subset of Python (downloads 9 MB with the first call)
- The files are a scratchpad for the model, shared with Python: it can write, read, list and search text files. `/files` lists them with download links (one by one or all as a zip), `/files <path>` shows one. Files that are mentioned in an answer are download links, too. They are only kept in memory and gone after a reload or `/clear`. The file tools are off by default for LFM2.5-350M because of its small context, `/tools <name>` switches them on
- `/tools bash` switches on an experimental shell for the model, off by default: [just-bash](https://github.com/vercel-labs/just-bash), simulated in the page, without network, git or other programs. It works on the same files, those of a mounted folder can't be deleted (loads about 0.4 MB with the first call)
- Drop text files anywhere on the screen to add them to these files and mention them in your message (`@data.csv`). Type `@` to mention any of the files, existing ones are highlighted. The model gets small files completely, from larger ones only the first lines and a hint how to read the rest with its tools
- `/mount` lets the model read a local folder, e.g. a code repo (only in Chromium browsers like Chrome or Edge). The folder is never changed: what the model writes stays in memory. Common secret files like `.env`, binary files and everything in `.gitignore` are left out. With a cloud model of Ollama, the files it reads are sent to the server: you are asked once per chat before. `/mount none` or `/clear` removes the folder again
- Change the system prompt (`/system`) and the sampling (`/set`), or let models that think first answer right away (`/thinking off`)
- Expand the trace below each answer to see the exact prompts with special tokens, the raw outputs, tool calls and timings

LFM2.5-350M is a very small model: expect wrong answers, and tools that are skipped or called with wrong arguments. Its chat context is limited to 2,048 tokens, that of LFM3-1.7B to 16,384.

Ollama is expected at `http://localhost:11434`, with a context of up to 16,384 tokens. By default, it only allows pages from `localhost`. To use it from another origin, start it with e.g. `OLLAMA_ORIGINS=https://neuralnetvis.app ollama serve`. The traces don't contain the exact prompts then.

## Development

```
pnpm install
pnpm dev    # http://localhost:3000
pnpm test
pnpm test:webgpu    # 4-bit weights, in your installed Chrome (after tfjs updates or changes in src/model/packed)
pnpm eval    # agent evals with a local Ollama model (default: lfm3), see pnpm eval --help
```

## Folder Structure

```
├── public              # assets: datasets, fonts, images and TensorFlow's WebAssembly backend
├── src
│   └── agent/          # LLM agent of the chat: loop, tools and model backends (independent of the UI)
│   └── app/            # layout and pages for the Next.js App Router
│   └── components/     # main UI components: header, menu, tile grid, status bar, etc.
│   └── contents/       # lessons and specific UI elements for lessons
│   └── data/           # dataset definitions and all logic related to loading and storing datasets
│   └── model/          # everything related to TensorFlow.js and ML: model creation, training, activations, weights and biases
│   └── neuron-layers/  # here is where internal layer and neuron representations are generated for a given model
│   └── scene-views/    # 3d-model rendering with three.js, evaluation view, deck.gl map and other scene-specific components
│   └── store/          # a global Zustand store for UI settings and scoped stores for every scene
│   └── utils/          # everything else
```

## Resources, Inspirations, and Credits

- [Stanford University CS231n – Deep Learning for Computer Vision](https://cs231n.github.io): A great resource for all the theory behind this project
- [An Interactive Node-Link Visualization of Convolutional Neural Networks](https://adamharley.com/nn_vis/) by Adam W. Harley
- TensorFlow's [Neural Network Playground](https://playground.tensorflow.org/)
- Google's [Teachable Machine](https://teachablemachine.withgoogle.com)
- The logo and the lesson headings use a modified version of the _BlurVision ASCII_ font by Aiden Neuding using patorjk's [figlet.js](https://github.com/patorjk/figlet.js) for ASCII Art

```
▓████████▓   ▓█▓    ▓█▓    ▓██████▓    ▓███████▓    ▓█▓    ▓█▓    ▓███████▓   ▓█▓
   ▓█▓       ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓          ▓█▓
   ▓█▓       ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓          ▓█▓
   ▓█▓       ▓████████▓   ▓████████▓   ▓█▓    ▓█▓   ▓███████▓     ▓██████▓    ▓█▓
   ▓█▓       ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓          ▓█▓   ▓█▓
   ▓█▓       ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓          ▓█▓
   ▓█▓       ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓█▓    ▓█▓   ▓███████▓    ▓█▓
```
