# VexaSign-KSL-Translator

Imagine being a brilliant student, eager to understand Physics, explore Chemistry, or create the next great invention, but the language used to teach you becomes your biggest barrier.

For many deaf and hard-of-hearing students, this is a reality. Communication barriers can limit classroom participation, access to learning materials, and opportunities to explore science and technology.

What if technology could help bridge that gap?

Introducing VexaSign — an AI-powered, offline-oriented communication system that translates sign language into text and speech, and spoken language into visual signs. By connecting deaf and hearing individuals, VexaSign aims to make education more accessible, inclusive, and interactive.

--------------------------------------------HOW IT WORKS----------------------------------------------<br>
VexaSign uses two main components:
- Sign recognition: MediaPipe detects hand landmarks, which a machine learning model built with scikit-learn uses to recognize gestures and translate them into text and speech.
- Speech recognition: Vosk converts spoken language into text, which is then presented visually to support communication.
Together, these technologies enable interaction between sign language and speech users.
----------------------------------WHY I DEVELOPED THIS VEXASIGN---------------------------------------<br>
The idea came from visiting a school with deaf students during a competition. I noticed that communication was difficult, with students relying on written notes and interpreters to interact with others.

This made me think beyond communication and consider their education. How easily can deaf students access subjects such as Physics, Chemistry, Biology, and Computer Studies when specialized teachers or interpreters are unavailable?

I began exploring how AI could help bridge this gap. This led to VexaSign, a system designed to translate sign language into speech and spoken language into visual signs, supporting communication and potentially improving access to education.<br>
----------------------------------DEVELOPMENT PROCESS----------------------------------<br>
VexaSign was developed through an iterative process involving three main stages:
1. Sign recognition: MediaPipe extracts hand landmarks, which are processed by a machine learning model trained using collected sign-language data.
2. Speech recognition: Vosk converts spoken language into text, with additional corrections to improve recognition.
3. Integration and testing: Both modules were integrated into a Tkinter interface. Repeated testing helped address challenges such as lighting variations, inconsistent recognition, and speech errors.
The result is an offline-oriented communication system designed to make interaction more accessible.


----------------------------------FEATURES----------------------------------<br>                                                                                                                                       
It has features like :                                                                                                                  
 * 1.Letter recognition                                                                                                                       
 * 2.Word formation                                                                                                                            
 * 3.Conversation Logging                                                                                                                          
 * 4.Real_time hand detection                                                                                                                     
 * 5.Accuracy of 98%
 * 6.Confidence Filtering                                                                                                                            


----------------------------------CHALLENGES FACED DURING DEVELOPMENT AND TESTING----------------------------------<br>
  * Poor lighting affecting detection of hand landmarks
  * Similar shape/position/  causing confusion
  * Camera quality limitations
  * Misrecognization  of words


----------------------------------SOLUTIONS IMPLEMENTED----------------------------------<br>
 * Improved lighting conditions
 * Reduced similar gesture classes
 * Added confidence filtering
 * Increased dataset size and variation


----------------------------------LIMITATIONS----------------------------------<br>
 * Only supports static gestures
 * Does not support input of motion-based signs (e.g., J, Z)
 * Limited vocabulary
 * Works best under good lighting
 * Supports one type of sign language
 * Sometimes slow

Images
1.Data Collection
<img width="1440" height="900" alt="Image" src="https://github.com/user-attachments/assets/979a1f6e-5ab8-417b-9550-00d14c014f96" />

----------------------------------------------------------------------------------------------------------------------------------------

2.Predict/testing
<img width="642" height="512" alt="Image" src="https://github.com/user-attachments/assets/02a38d6b-c836-45b5-aa36-14371f111e82" />

----------------------------------------------------------------------------------------------------------------------------------------

3.Training and Accuracy
<img width="730" height="467" alt="Image" src="https://github.com/user-attachments/assets/6ead6cd2-6772-44f3-b22f-0f4d547f5ff9" />

----------------------------------------------------------------------------------------------------------------------------------------

4.Sign to text
<img width="979" height="512" alt="Image" src="https://github.com/user-attachments/assets/1b7e9365-fcc5-4107-8ff8-8001517e4385" />

----------------------------------------------------------------------------------------------------------------------------------------

5.Sign Manual
<img width="377" height="330" alt="Image" src="https://github.com/user-attachments/assets/65810b2d-328c-44dc-972e-7e01f48d0ef6" />

----------------------------------------------------------------------------------------------------------------------------------------

6.APP GUI 
<img width="802" height="532" alt="Image" src="https://github.com/user-attachments/assets/05aa3bf6-0573-4eeb-8010-7aa9fdf33e4b" />

<img width="1440" height="861" alt="VSign" src="https://github.com/user-attachments/assets/9b03628d-d2b7-43e1-be73-7a1bd197aa55" />
----------------------------------------------------------------------------------------------------------------------------------------

Contact Information:
Ishmaelmboya111@gmail.com

Ishmael Mboya © 2026
