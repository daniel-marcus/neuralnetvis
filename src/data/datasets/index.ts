import { handPose } from "./hand-pose"
import { mnist } from "./mnist"
import { fashionMnist } from "./fashion-mnist"
import { cifar10 } from "./cifar10"
import { cifar100 } from "./cifar100"
import { californiaHousing } from "./california-housing"
import { autoMpg } from "./auto-mpg"
import { mobileNetV2_96, mobileNetV2_224 } from "./mobilenet-v2"
import { imdb } from "./imdb"
import { quickDraw } from "./quickdraw"
import { tweets } from "./tweets"
import { tinyStories } from "./tinystories"
import { gpt2 } from "./gpt2"
import { lfm2 } from "./lfm2"
import { lfm3 } from "./lfm3"
import type { DatasetDef } from "@/data/types"

export const datasets: DatasetDef[] = [
  quickDraw,
  mobileNetV2_96,
  mobileNetV2_224,
  handPose,
  fashionMnist,
  californiaHousing,
  cifar10,
  autoMpg,
  cifar100,
  mnist,
  imdb,
  tweets,
  tinyStories,
  gpt2,
  lfm2,
  lfm3,
] as const
