# Songwriting with multiple references

[Queue this example](../comfy/studio/workflows/songwriting.json) with [MOSS Music](moss_music.md), heartmula.wav and ace_flash.wav. Chain Describe a Music Reference nodes. Give each recording a specific role such as instrumentation or vocal delivery. The MUSIC_REFERENCE connection holds pairs of focus and generated description. Review these before using the result as a style prompt. They are text, so timing, melody and singer identity do not carry over.

Write, Revise or Translate a Song accepts this chain optionally. Select write for a draft, revise for an existing lyric, translate for another language, arrange for a section plan or style for a generation prompt. Connect the text output to an appropriate generator or save it and edit before rendering. The second output records the supplied references as JSON.

The two-recording example translated the two lines into Spanish and retained the verse tag at temperature zero. The first translation line omitted the explicit mention of lights. Check language, meaning, syllable counts and section tags before synthesis. The requested word count on the style prompt was also exceeded.
