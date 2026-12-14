const languages = {
  "en-IN": "English (India)", "en-US": "English (US)", "hi-IN": "Hindi", "ta-IN": "Tamil", hinglish: "Hinglish"
};

export function localizedLanguage(mode) {
  return languages[mode] ?? languages["en-IN"];
}

const confirmations = {
  home: ["Home.", "मुख्य स्क्रीन खुल गई है।", "Home screen khul gayi hai."],
  settingsOpen: ["Settings open.", "सेटिंग्स खुल गई हैं।", "Settings khul gayi hain."],
  settingsClose: ["Settings closed.", "सेटिंग्स बंद हैं।", "Settings band hain."],
  voiceMode: ["Voice First mode.", "आवाज़ वाला मोड चालू है।", "Voice First mode chalu hai."],
  lowVisionMode: ["Low Vision mode.", "लो विज़न मोड चालू है।", "Low Vision mode chalu hai."],
  cameraMode: ["Camera First mode.", "कैमरा मोड चालू है।", "Camera mode chalu hai."],
  contrastOn: ["High contrast on.", "हाई कॉन्ट्रास्ट चालू है।", "High contrast on hai."],
  contrastOff: ["High contrast off. Low Vision mode retains its high-contrast palette.", "हाई कॉन्ट्रास्ट बंद है। लो विज़न मोड में हाई कॉन्ट्रास्ट बना रहेगा।", "High contrast setting off hai. Low Vision mode high contrast mein rahega."],
  darkMode: ["Dark theme selected.", "डार्क थीम चुनी गई है।", "Dark theme select ho gayi hai."],
  lightMode: ["Light theme selected.", "लाइट थीम चुनी गई है।", "Light theme select ho gayi hai."],
  slower: ["Speaking more slowly.", "अब धीरे बोलूँगा।", "Ab dheere bolunga."],
  faster: ["Speaking faster.", "अब तेज़ बोलूँगा।", "Ab tez bolunga."],
  rateLimit: ["The speech rate is already at its limit.", "बोलने की गति पहले से सीमा पर है।", "Speech speed pehle se limit par hai."],
  handsOn: ["Hands-free sessions enabled. Select Start Hands-Free Session to begin.", "हैंड्स फ्री सत्र सक्षम हैं। शुरू करने के लिए हैंड्स फ्री बटन दबाएँ।", "Hands-free sessions enable ho gaye hain. Shuru karne ke liye Start Hands-Free Session dabayein."],
  handsOff: ["Hands-free sessions disabled.", "हैंड्स फ्री सत्र बंद हैं।", "Hands-free sessions band hain."],
  listenStop: ["Listening stopped.", "सुनना बंद कर दिया है।", "Sunna band kar diya hai."]
};

export function navigationConfirmation(intent, mode, detail = "") {
  const index = mode === "hi-IN" ? 1 : mode === "hinglish" ? 2 : 0;
  if (intent === "bothLanguage" || intent === "outputLanguage") {
    const both = intent === "bothLanguage";
    if (index === 1) return both ? "सुनने और बोलने की भाषा हिंदी है।" : "बोलने की भाषा हिंदी है। सुनने की भाषा वही है।";
    if (index === 2) return both ? "Recognition aur speech ki language Hinglish hai." : "Speech ki language Hinglish hai. Recognition language wahi hai.";
    return both ? `Recognition and speech set to ${localizedLanguage(mode)}.`
      : `Speech set to ${localizedLanguage(mode)}. Recognition language is unchanged.`;
  }
  if (intent.startsWith("text") && detail) {
    const scale = detail.match(/\d+%/)?.[0];
    return index === 1 ? `अक्षरों का आकार ${scale} है।` : index === 2 ? `Text size ${scale} hai.` : detail;
  }
  return confirmations[intent]?.[index] ?? detail;
}
