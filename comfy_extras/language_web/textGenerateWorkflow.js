import { app } from "../../scripts/app.js";

function restorePromptSlot(graph) {
  const slots = new Map();
  for (const node of graph.nodes ?? []) {
    if (node.type !== "TextGenerateV2" || node.inputs?.[0]?.name !== "clip") continue;
    const inputs = node.inputs;
    const index = inputs.findIndex(input => input.name === "prompt" && input.link != null);
    if (index <= 1) continue;

    // Older workflows saved the prompt after the media inputs. Move it before
    // the frontend rebuilds the node, while both ends of each link are known.
    inputs.splice(1, 0, inputs.splice(index, 1)[0]);
    for (let slot = 1; slot <= index; slot++) {
      if (inputs[slot].link != null) slots.set(inputs[slot].link, slot);
    }
  }
  for (const link of graph.links ?? []) {
    if (Array.isArray(link)) {
      if (slots.has(link[0])) link[4] = slots.get(link[0]);
    } else if (slots.has(link.id)) {
      link.target_slot = slots.get(link.id);
    }
  }
  for (const subgraph of graph.definitions?.subgraphs ?? []) restorePromptSlot(subgraph);
}

app.registerExtension({
  name: "Comfy.TextGenerateWorkflow",
  beforeConfigureGraph: restorePromptSlot,
});
