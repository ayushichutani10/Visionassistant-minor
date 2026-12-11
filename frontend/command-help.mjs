import { commandCategories, commandRegistry, normalizeTranscript } from "./voice-commands.mjs";

const languages = { en: ["English", "en"], hi: ["Hindi", "hi"], mixed: ["Hinglish", "en-IN"] };

export function setupCommandHelp() {
  const search = document.querySelector("#command-search");
  const categories = document.querySelector("#command-category");
  const language = document.querySelector("#command-language");
  const content = document.querySelector("#voice-command-examples");
  const count = document.querySelector("#command-match-count");
  for (const category of Object.keys(commandCategories)) {
    const option = document.createElement("option");
    option.value = category;
    option.textContent = category;
    categories.append(option);
  }

  function render() {
    const query = normalizeTranscript(search.value ?? "");
    const spoken = { en: [], hi: [], mixed: [] };
    const sections = [];
    let matches = 0;
    for (const [category, intents] of Object.entries(commandCategories)) {
      if (categories.value && categories.value !== category) continue;
      const section = document.createElement("section");
      const heading = document.createElement("h3");
      heading.textContent = category;
      section.append(heading);
      for (const [key, [label, lang]] of Object.entries(languages)) {
        if (language.value && language.value !== key) continue;
        const phrases = commandRegistry.filter(entry => intents.includes(entry.intent))
          .flatMap(entry => query
            ? entry[key].filter(phrase => normalizeTranscript(phrase).includes(query))
            : entry[key].slice(0, 1));
        if (!phrases.length) continue;
        matches += phrases.length;
        spoken[key].push(...phrases);
        const title = document.createElement("p");
        title.textContent = label;
        const list = document.createElement("ul");
        list.lang = lang;
        for (const phrase of phrases) {
          const item = document.createElement("li");
          item.textContent = phrase;
          list.append(item);
        }
        section.append(title, list);
      }
      if (section.children.length > 1) sections.push(section);
    }
    content.replaceChildren(...sections);
    count.textContent = matches ? `${matches} command examples.` : "No commands match. Try another search or filter.";
    return spoken;
  }

  search.addEventListener("input", render);
  categories.addEventListener("change", render);
  language.addEventListener("change", render);
  render();
  return preferred => {
    const key = language.value || preferred;
    const results = render();
    return { text: results[key].join(", "), key };
  };
}
