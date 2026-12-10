"""Hindi and Tamil display names for the canonical YOLO COCO labels."""

_ROWS = """person|व्यक्ति|நபர்
bicycle|साइकिल|மிதிவண்டி
car|कार|கார்
motorcycle|मोटरसाइकिल|மோட்டார் சைக்கிள்
airplane|हवाई जहाज़|விமானம்
bus|बस|பேருந்து
train|रेलगाड़ी|ரயில்
truck|ट्रक|சரக்கு வண்டி
boat|नाव|படகு
traffic light|यातायात संकेत|போக்குவரத்து விளக்கு
fire hydrant|अग्निशमन जल नल|தீயணைப்பு நீர்க்குழாய்
stop sign|रुकने का संकेत|நிறுத்தக் குறியீடு
parking meter|पार्किंग मीटर|வாகன நிறுத்தக் கட்டண மீட்டர்
bench|बेंच|நீளிருக்கை
bird|पक्षी|பறவை
cat|बिल्ली|பூனை
dog|कुत्ता|நாய்
horse|घोड़ा|குதிரை
sheep|भेड़|செம்மறியாடு
cow|गाय|பசு
elephant|हाथी|யானை
bear|भालू|கரடி
zebra|ज़ेब्रा|வரிக்குதிரை
giraffe|जिराफ़|ஒட்டகச்சிவிங்கி
backpack|पीठ का बैग|முதுகுப்பை
umbrella|छाता|குடை
handbag|हैंडबैग|கைப்பை
tie|टाई|கழுத்துப்பட்டை
suitcase|सूटकेस|பயணப்பெட்டி
frisbee|उड़न तश्तरी|பறக்கும் வட்டு
skis|स्की|பனிச்சறுக்குப் பலகைகள்
snowboard|स्नोबोर्ड|பனிச்சறுக்குப் பலகை
sports ball|खेल की गेंद|விளையாட்டுப் பந்து
kite|पतंग|பட்டம்
baseball bat|बेसबॉल का बल्ला|பேஸ்பால் மட்டை
baseball glove|बेसबॉल का दस्ताना|பேஸ்பால் கையுறை
skateboard|स्केटबोर्ड|சக்கரச் சறுக்குப் பலகை
surfboard|सर्फ़बोर्ड|அலைச்சறுக்குப் பலகை
tennis racket|टेनिस रैकेट|டென்னிஸ் மட்டை
bottle|बोतल|பாட்டில்
wine glass|वाइन का गिलास|வைன் குவளை
cup|कप|கோப்பை
fork|काँटा|முள்கரண்டி
knife|चाकू|கத்தி
spoon|चम्मच|கரண்டி
bowl|कटोरा|கிண்ணம்
banana|केला|வாழைப்பழம்
apple|सेब|ஆப்பிள்
sandwich|सैंडविच|சாண்ட்விச்
orange|संतरा|ஆரஞ்சுப் பழம்
broccoli|ब्रोकली|ப்ரோக்கோலி
carrot|गाजर|கேரட்
hot dog|हॉट डॉग|ஹாட் டாக்
pizza|पिज़्ज़ा|பீட்சா
donut|डोनट|டோனட்
cake|केक|கேக்
chair|कुर्सी|நாற்காலி
couch|सोफ़ा|சோபா
potted plant|गमले का पौधा|தொட்டிச் செடி
bed|बिस्तर|படுக்கை
dining table|खाने की मेज़|உணவு மேசை
toilet|शौचालय|கழிப்பறை
tv|टीवी|தொலைக்காட்சி
laptop|लैपटॉप|மடிக்கணினி
mouse|कंप्यूटर माउस|கணினிச் சுட்டி
remote|रिमोट|தொலைஇயக்கி
keyboard|कीबोर्ड|விசைப்பலகை
cell phone|मोबाइल फ़ोन|கைப்பேசி
microwave|माइक्रोवेव|மைக்ரோவேவ் அடுப்பு
oven|ओवन|சுடும் அடுப்பு
toaster|टोस्टर|ரொட்டி வாட்டி
sink|सिंक|கழுவும் தொட்டி
refrigerator|फ़्रिज|குளிர்சாதனப் பெட்டி
book|किताब|புத்தகம்
clock|घड़ी|கடிகாரம்
vase|फूलदान|பூச்சாடி
scissors|कैंची|கத்தரிக்கோல்
teddy bear|टेडी बियर|கரடி பொம்மை
hair drier|हेयर ड्रायर|முடி உலர்த்தி
toothbrush|दाँतों का ब्रश|பல் துலக்கி"""

COCO_LABELS = {
    name: {"hi": hindi, "ta": tamil}
    for name, hindi, tamil in (line.split("|") for line in _ROWS.splitlines())
}
