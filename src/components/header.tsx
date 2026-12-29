"use client"

import { useState } from "react"
import Headroom from "react-headroom"
import { Logo } from "./logo"
import { useIsSplit } from "./chat/split"
import { TabMenu, useIsPlayMode } from "./tab-menu"

export const Header = () => {
  const [showGradient, setShowGradient] = useState(false)
  const isPlayMode = useIsPlayMode()
  const isSplit = useIsSplit()
  return (
    <div
      className={`${
        isPlayMode ? "fixed" : "relative"
      } z-30 top-0 left-0 w-screen pointer-events-none select-none`}
    >
      <Headroom
        disable={isPlayMode}
        onPin={() => setShowGradient(true)}
        onUnpin={() => setShowGradient(false)}
        onUnfix={() => setShowGradient(false)}
      >
        <div className={`flex justify-between items-start`}>
          <div
            className={`${
              !showGradient ? "hidden overlay-scrolled:block!" : ""
            } xl:hidden absolute h-30 overlay-scrolled:h-(--header-height) inset-0 bg-linear-to-b from-background
           to-transparent z-[-1]`}
          />
          <Logo />
          {!isSplit && <TabMenu />}
        </div>
      </Headroom>
    </div>
  )
}
