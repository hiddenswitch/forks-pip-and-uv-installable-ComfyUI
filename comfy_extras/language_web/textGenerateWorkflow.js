import { app } from "../../scripts/app.js";

function restoreTextGenerateInputs(graph) {
  const slots = new Map();
  for (const node of graph.nodes ?? []) {
    if (node.type !== "TextGenerateV2" || node.inputs?.[0]?.name !== "clip") continue;
    const inputs = node.inputs;
    const index = inputs.findIndex(input => input.name === "prompt" && input.link != null);

    // Older workflows saved the prompt after the media inputs. Move it before
    // the frontend rebuilds the node, while both ends of each link are known.
    if (index > 1) inputs.splice(1, 0, inputs.splice(index, 1)[0]);

    // Some frontends serialize dynamic group headers alongside the actual
    // sockets. The frontend recreates the headers when building this node.
    node.inputs = inputs.filter(input => !(
      input.link == null && ["images", "videos", "audios"].includes(input.name) &&
      inputs.some(child => child.name?.startsWith(input.name + "."))
    ));
    for (let slot = 0; slot < node.inputs.length; slot++) {
      if (node.inputs[slot].link != null) slots.set(node.inputs[slot].link, slot);
    }
  }
  for (const link of graph.links ?? []) {
    if (Array.isArray(link)) {
      if (slots.has(link[0])) link[4] = slots.get(link[0]);
    } else if (slots.has(link.id)) {
      link.target_slot = slots.get(link.id);
    }
  }
  for (const subgraph of graph.definitions?.subgraphs ?? []) restoreTextGenerateInputs(subgraph);
}

app.registerExtension({
  name: "Comfy.TextGenerateWorkflow",
  beforeConfigureGraph: restoreTextGenerateInputs,
});
