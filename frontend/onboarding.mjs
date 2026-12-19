const lessons = {
  en: [
    "Welcome to VisionAssistant. When the backend is available, you can identify objects, read text, and check printed expiry dates. Currency recognition is currently unavailable. Camera capture and voice controls work independently.",
    "Select Start Listening and say one command, such as Start camera, Take a photo, Detect objects, Read text, Recognize currency, or Check expiry date. You can also use the camera and feature buttons.",
    "Use Repeat Result to hear the current result and Stop Speaking to silence the app. In Settings, change the interface mode, recognition language, and output language. Open Voice command help for more examples."
  ],
  hi: [
    "VisionAssistant में आपका स्वागत है। बैकएंड उपलब्ध होने पर आप वस्तुओं की पहचान कर सकते हैं, टेक्स्ट पढ़ सकते हैं और छपी हुई एक्सपायरी डेट देख सकते हैं। मुद्रा की पहचान अभी उपलब्ध नहीं है। कैमरा और आवाज़ के नियंत्रण अलग से काम करते हैं।",
    "सुनना शुरू करने वाला बटन दबाएँ और एक निर्देश दें। उदाहरण के लिए, कैमरा चालू करो, फोटो खींचो, वस्तु पहचानो, टेक्स्ट पढ़ो, नोट पहचानो या एक्सपायरी डेट बताओ। कैमरा और सुविधाओं के बटन भी इस्तेमाल कर सकते हैं।",
    "परिणाम सुनने के लिए रिपीट रिज़ल्ट और आवाज़ रोकने के लिए स्टॉप स्पीकिंग दबाएँ। सेटिंग्स में इंटरफ़ेस, सुनने और बोलने की भाषाएँ बदलें। उदाहरणों के लिए वॉइस कमांड सहायता खोलें।"
  ],
  mixed: [
    "Welcome to VisionAssistant. Backend available hone par aap objects identify kar sakte hain, text padh sakte hain aur printed expiry date check kar sakte hain. Currency recognition abhi available nahi hai. Camera aur voice controls alag se kaam karte hain.",
    "Start Listening button dabayein aur ek command bolein, jaise Camera chalu karo, Photo kheecho, Object detect karo, Text padho, Currency check karo ya Expiry date batao. Camera aur feature buttons bhi use kar sakte hain.",
    "Result dobara sunne ke liye Repeat Result dabayein. Awaaz rokne ke liye Stop Speaking dabayein. Settings mein interface mode, recognition language aur speech language change karein. Examples ke liye Voice command help kholein."
  ]
};
const locales = { en: "en-IN", hi: "hi-IN", mixed: "en-IN" };
const key = "visionassistant.onboarding";

export function setupOnboarding(playback) {
  const dialog = document.querySelector("#onboarding-dialog");
  const invitation = document.querySelector("#onboarding-invitation");
  const language = document.querySelector("#tutorial-language");
  const content = document.querySelector("#tutorial-content");
  const status = document.querySelector("#tutorial-status");
  const pause = document.querySelector("#tutorial-pause");
  const resume = document.querySelector("#tutorial-resume");
  let opener;
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    invitation.hidden = saved?.completed === true;
    if (Object.hasOwn(lessons, saved?.language)) language.value = saved.language;
  } catch {
    invitation.hidden = false;
  }

  function render() {
    const paragraphs = lessons[language.value] ?? lessons.en;
    content.lang = locales[language.value] ?? "en-IN";
    content.replaceChildren(...paragraphs.map(text => {
      const paragraph = document.createElement("p");
      paragraph.textContent = text;
      return paragraph;
    }));
    return paragraphs.join(" ");
  }

  function state(message, playing = false, paused = false) {
    status.textContent = message;
    pause.setAttribute("aria-disabled", String(!playing || paused));
    resume.setAttribute("aria-disabled", String(!playing || !paused));
  }

  function markComplete() {
    invitation.hidden = true;
    try {
      localStorage.setItem(key, JSON.stringify({ completed: true, language: language.value }));
    } catch {
      // The invitation stays dismissed until the next visit.
    }
  }

  function open(source = document.activeElement) {
    if (dialog.open) return;
    if (document.querySelector("#settings-dialog").open) {
      closeSettings({ restoreFocus: false });
      source = document.querySelector("#settings-open");
    }
    opener = source;
    document.dispatchEvent(new CustomEvent("visionassistant:tutorial"));
    render();
    state("Instructions ready.");
    dialog.showModal();
    document.querySelector("#tutorial-title").focus();
  }

  function finish() {
    markComplete();
    if (dialog.open) {
      dialog.close();
    } else {
      document.querySelector("#home-heading").focus();
    }
  }

  function play() {
    playback.stop("tutorial");
    state("Playing instructions.", true);
    if (!playback.speak(render(), {
      lang: locales[language.value] ?? "en-IN", kind: "tutorial",
      onFinished: reason => state(reason === "error" ? "Playback unavailable. The instructions are visible below the language control."
        : reason === "end" ? "Instructions finished." : "Instructions stopped.")
    })) state("Playback unavailable. The instructions are visible below the language control.");
  }

  dialog.addEventListener("close", () => {
    playback.stop("tutorial");
    const target = invitation.hidden && opener === document.querySelector("#onboarding-start")
      ? document.querySelector("#home-heading") : opener;
    target?.focus();
    opener = null;
  });
  for (const id of ["#onboarding-start", "#onboarding-replay"]) {
    document.querySelector(id).addEventListener("click", event => open(event.currentTarget));
  }
  for (const id of ["#onboarding-dismiss", "#tutorial-done", "#tutorial-skip"]) {
    document.querySelector(id).addEventListener("click", finish);
  }
  document.querySelector("#tutorial-play").addEventListener("click", play);
  pause.addEventListener("click", () => {
    if (playback.pause()) state("Instructions paused.", true, true);
  });
  resume.addEventListener("click", () => {
    if (playback.resume()) state("Playing instructions.", true);
  });
  language.addEventListener("change", () => {
    playback.stop("tutorial");
    render();
    state("Instructions ready.");
  });
  document.addEventListener("visionassistant:reset", () => {
    try { localStorage.removeItem(key); } catch { /* Storage may be blocked. */ }
    invitation.hidden = false;
    language.value = "en";
  });
  return {
    open, play,
    closeToHome() {
      if (dialog.open) {
        opener = document.querySelector("#home-heading");
        dialog.close();
      }
    }
  };
}
