const responses = {
  ready: ["Camera is ready.", "कैमरा तैयार है।", "Camera ready hai."],
  captured: ["Image captured successfully.", "फोटो सफलतापूर्वक खींच ली गई है।", "Photo capture ho gayi hai."],
  stopped: ["Camera stopped.", "कैमरा बंद है।", "Camera band hai."],
  permission: [
    "Please allow camera access. If needed, select Start Camera manually, then try again.",
    "कृपया कैमरे की अनुमति दें। ज़रूरत हो तो स्टार्ट कैमरा बटन दबाएँ और फिर से कोशिश करें।",
    "Please camera permission allow karein. Zaroorat ho to Start Camera button dabayein, phir try karein."
  ],
  cameraTimeout: [
    "The camera did not become ready in time. Check the permission prompt and try Start Camera.",
    "कैमरा समय पर तैयार नहीं हुआ। अनुमति संदेश देखें और स्टार्ट कैमरा दबाएँ।",
    "Camera time par ready nahi hua. Permission prompt check karein aur Start Camera try karein."
  ],
  cameraUnavailable: [
    "The camera is unavailable. Check the camera status for details.",
    "कैमरा उपलब्ध नहीं है। जानकारी के लिए कैमरे की स्थिति देखें।",
    "Camera available nahi hai. Details ke liye camera status dekhein."
  ],
  captureFailed: [
    "The photo could not be captured. Try again when the camera is ready.",
    "फोटो नहीं खींची जा सकी। कैमरा तैयार होने पर फिर कोशिश करें।",
    "Photo capture nahi ho payi. Camera ready hone par dobara try karein."
  ],
  alreadyCaptured: [
    "A photo is already captured. Say Retake Image to take another.",
    "एक फोटो पहले से है। नई फोटो के लिए कहें, दोबारा फोटो लो।",
    "Photo already capture ho gayi hai. Nayi photo ke liye bolein, dobara photo lo."
  ],
  noAlternative: ["No other camera is available.", "दूसरा कैमरा उपलब्ध नहीं है।", "Dusra camera available nahi hai."],
  disconnected: ["The camera disconnected.", "कैमरा डिस्कनेक्ट हो गया है।", "Camera disconnect ho gaya hai."],
  busy: ["The camera is busy. Wait and try again.", "कैमरा व्यस्त है। रुककर फिर कोशिश करें।", "Camera busy hai. Thoda ruk kar try karein."],
  unknown: [
    "I could not understand your command.",
    "मुझे आपका निर्देश समझ नहीं आया।",
    "Command samajh nahi aayi."
  ],
  "no-speech": ["No speech was heard. Try again.", "कोई आवाज़ नहीं सुनाई दी। फिर से कोशिश करें।", "Awaaz sunai nahi di. Dobara try karein."],
  "not-allowed": ["Please allow microphone access.", "कृपया माइक्रोफ़ोन की अनुमति दें।", "Please microphone permission allow karein."],
  network: ["The speech service could not connect.", "वाक् सेवा से संपर्क नहीं हो सका।", "Speech service connect nahi ho payi."],
  language: ["The browser does not support this recognition language.", "ब्राउज़र इस भाषा में आवाज़ नहीं पहचान सकता।", "Browser is language mein speech recognize nahi kar sakta."],
  recognitionError: ["Voice recognition failed. Try again.", "आवाज़ की पहचान नहीं हो सकी। फिर से कोशिश करें।", "Voice recognition nahi ho payi. Dobara try karein."],
  object: ["Object detection selected.", "वस्तु पहचान चुनी गई है।", "Object detection select ho gaya hai."],
  ocr: ["Text recognition selected.", "टेक्स्ट पहचान चुनी गई है।", "Text recognition select ho gaya hai."],
  currency: ["Currency recognition selected.", "मुद्रा पहचान चुनी गई है।", "Currency recognition select ho gaya hai."],
  expiry: ["Expiry date detection selected.", "समाप्ति तिथि की पहचान चुनी गई है।", "Expiry date detection select ho gaya hai."],
  unavailableResult: [
    "Processing is unavailable until the backend is connected.",
    "बैकएंड जुड़ने तक प्रोसेसिंग उपलब्ध नहीं है।",
    "Backend connect hone tak processing available nahi hai."
  ]
};

const cameraKeys = {
  NotAllowedError: "permission", SecurityError: "permission",
  FrameTimeout: "cameraTimeout", AccessTimeout: "cameraTimeout"
};

export function responseText(key, mode) {
  const index = mode === "hi-IN" ? 1 : mode === "hinglish" ? 2 : 0;
  return Object.hasOwn(responses, key) ? responses[key][index] : "";
}

export function cameraResponse(outcome, mode) {
  if (outcome.code === "off") {
    return outcome.message;
  }
  const key = Object.hasOwn(cameraKeys, outcome.code) ? cameraKeys[outcome.code] : outcome.code;
  return responseText(key, mode) || (mode.startsWith("en-")
    ? outcome.message : responseText("cameraUnavailable", mode));
}
