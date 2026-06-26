#include <opencv2/opencv.hpp>
#include <iostream>

using namespace std;
using namespace cv;

int main() {
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cout << "Error: Could not open the webcam!" << endl;
        return -1;
    }

    CascadeClassifier faceCascade;
    
    if (!faceCascade.load("/opt/homebrew/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")) {
        if (!faceCascade.load("haarcascade_frontalface_default.xml")) {
            cout << "Error: Could not load haarcascade_frontalface_default.xml!" << endl;
            cout << "Please download it or ensure the path is correct." << endl;
            return -1;
        }
    }

    const double KNOWN_FACE_WIDTH = 14.5;    
    const double FOCAL_LENGTH_FACTOR = 558.6; 

    Mat frame, gray;
    cout << "Face Tracking & Distance Estimation Active!" << endl;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        cvtColor(frame, gray, COLOR_BGR2GRAY);
        equalizeHist(gray, gray);

        vector<Rect> faces;
        faceCascade.detectMultiScale(gray, faces, 1.1, 5, 0, Size(30, 30));

        for (size_t i = 0; i < faces.size(); i++) {
            rectangle(frame, faces[i], Scalar(0, 255, 0), 3);
            int pixelWidth = faces[i].width;
            double distanceCm = (KNOWN_FACE_WIDTH * FOCAL_LENGTH_FACTOR) / pixelWidth;

            string distanceText = "Dist: " + to_string(int(distanceCm)) + " cm";
            
            putText(frame, distanceText, Point(faces[i].x, faces[i].y - 10),
                    FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);
        }

        imshow("Strict Face Tracking & Distance", frame);

        char key = (char)waitKey(30);
        if (key == 'q' || key == 27) {
            break;
        }
    }

    return 0;
}