#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <numeric>

using namespace std;
using namespace cv;

class DistanceSmoother {
private:
    vector<double> history;
    size_t maxSize;
public:
    DistanceSmoother(size_t size = 10) : maxSize(size) {}
    
    double addAndSmooth(double val) {
        history.push_back(val);
        if (history.size() > maxSize) {
            history.erase(history.begin());
        }
        double sum = accumulate(history.begin(), history.end(), 0.0);
        return sum / history.size();
    }
};

int main() {

    // VideoCapture cap(1, CAP_DSHOW);


    // rtsp://192.168.144.25:8554/main.264
    string rtspUrl =
    "rtsp://192.168.144.25:8554/main.264";

    VideoCapture cap(rtspUrl, CAP_FFMPEG);

    if (!cap.isOpened())
    {
        cout << "Cannot open camera" << endl;
        return -1;
    }

    cout << "Camera opened successfully." << endl;

    if (!cap.isOpened()) {
        cout << "Error: Could not open the webcam!" << endl;
        return -1;
    }

    cap.set(CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(CAP_PROP_FRAME_HEIGHT, 720);

    CascadeClassifier faceCascade;
    if (!faceCascade.load("../../data/haarcascade_frontalface_default.xml")) {
        cout << "Error: Could not load ../data/haarcascade_frontalface_default.xml" << endl;
        return -1;
    }

    const double KNOWN_FACE_WIDTH = 15.0;    
    
    const double FOCAL_LENGTH_FACTOR = 950.0; 

    DistanceSmoother smoother(12); 
    Mat frame, gray;
    cout << "Robust Face Tracking & Distance Estimation Active (Target: Up to 3 Meters)!" << endl;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        cvtColor(frame, gray, COLOR_BGR2GRAY);
        equalizeHist(gray, gray);

        vector<Rect> faces;
        faceCascade.detectMultiScale(gray, faces, 1.05, 4, 0, Size(25, 25));

        for (size_t i = 0; i < faces.size(); i++) {
            rectangle(frame, faces[i], Scalar(0, 255, 0), 2);
            
            int pixelWidth = faces[i].width;
            double rawDistanceCm = (KNOWN_FACE_WIDTH * FOCAL_LENGTH_FACTOR) / pixelWidth;
            
            double smoothedDistanceCm = smoother.addAndSmooth(rawDistanceCm);
            double distanceMeters = smoothedDistanceCm / 100.0;

            string distanceText = format("Dist: %.2f m", distanceMeters);
            putText(frame, distanceText, Point(faces[i].x, faces[i].y - 10),
                    FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);
        }

        imshow("Robust Face Tracking & Distance", frame);

        char key = (char)waitKey(30);
        if (key == 'q' || key == 27) {
            break;
        }
    }
    return 0;
}