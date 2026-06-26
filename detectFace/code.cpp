#include <opencv2/opencv.hpp>
#include <iostream>

using namespace std;
using namespace cv;

int main() {
    // 1. Open the default webcam
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cout << "Error: Could not open the webcam!" << endl;
        return -1;
    }

    // 2. Load OpenCV's built-in Frontal Face Detector Model
    // On Mac Homebrew setups, we can use the web URL to download it automatically, 
    // or load it locally if you have the XML file. 
    CascadeClassifier faceCascade;
    
    // Attempting to load standard Haar Cascade path.
    // If this fails, make sure you download 'haarcascade_frontalface_default.xml' to your folder
    if (!faceCascade.load("/opt/homebrew/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")) {
        // Fallback: Check current directory if the above absolute path differs on your system
        if (!faceCascade.load("haarcascade_frontalface_default.xml")) {
            cout << "Error: Could not load haarcascade_frontalface_default.xml!" << endl;
            cout << "Please download it or ensure the path is correct." << endl;
            return -1;
        }
    }

    Mat frame, gray;
    cout << "Face Tracking Active. Moving forward/backward will scale the box dynamically!" << endl;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        // 3. Convert frame to Grayscale (Face detection works on grayscale images)
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        
        // Equalize histogram to handle changing lighting conditions
        equalizeHist(gray, gray);

        // 4. Detect faces
        vector<Rect> faces;
        // scaleFactor = 1.1 (Handles zooming/moving closer)
        // minNeighbors = 5 (Filters out false positives)
        faceCascade.detectMultiScale(gray, faces, 1.1, 5, 0, Size(30, 30));

        // 5. Draw tight bounding boxes around detected faces
        for (size_t i = 0; i < faces.size(); i++) {
            // Draw a tight green rectangle around the face coordinates
            rectangle(frame, faces[i], Scalar(0, 255, 0), 3);
            
            // Add a label
            putText(frame, "Face Tracked", Point(faces[i].x, faces[i].y - 10),
                    FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);
        }

        // Show the live result
        imshow("Strict Face Tracking", frame);

        // Press 'q' or 'ESC' to exit
        char key = (char)waitKey(30);
        if (key == 'q' || key == 27) {
            break;
        }
    }

    return 0;
}