import { acceptDecline } from "./accept-decline"
import { computeCsv } from "./compute-csv"
import { editFile } from "./edit-file"
import { editManyFiles } from "./edit-many-files"
import { findInFolder } from "./find-in-folder"
import { keepInstruction } from "./keep-instruction"
import { recallFact } from "./recall-fact"
import type { EvalTask } from "../types"

// Basic tasks catch regressions. The long ones need more than 4k tokens: there, they are supposed to fail without a
// context compaction, 16k is the upper bound. Their tools are limited, so that the files have to go through the context
export const tasks: EvalTask[] = [
  findInFolder,
  editFile,
  computeCsv,
  acceptDecline,
  recallFact,
  keepInstruction,
  editManyFiles,
]
