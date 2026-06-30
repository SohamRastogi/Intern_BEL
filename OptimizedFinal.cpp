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
    string rtspUrl = "rtsp://192.168.144.25:8554/main.264";
    VideoCapture cap(rtspUrl, CAP_FFMPEG);
    
    if (!cap.isOpened()) {
        cout << "Error: Could not open the Drone RTSP stream!" << endl;
        return -1;
    }

    cap.set(CAP_PROP_BUFFERSIZE, 1);          
    cap.set(CAP_PROP_OPEN_TIMEOUT_MSEC, 3000); 
    cap.set(CAP_PROP_READ_TIMEOUT_MSEC, 3000); 

    CascadeClassifier faceCascade;
    if (!faceCascade.load("/opt/homebrew/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")) {
        if (!faceCascade.load("haarcascade_frontalface_default.xml")) {
            cout << "Error: Could not load haarcascade_frontalface_default.xml!" << endl;
            return -1;
        }
    }

    const double KNOWN_FACE_WIDTH = 15.0;    
    const double FOCAL_LENGTH_FACTOR = 950.0; 

    DistanceSmoother smoother(12); 
    Mat frame, gray;
    int frameCounter = 0;
    
    cout << "Drone RTSP Tracking Pipeline Initialized & Active!" << endl;

    while (true) {
        if (!cap.read(frame)) {
            cout << "Frame drop detected. Attempting immediate re-connection..." << endl;
            cap.release();
            while (!cap.open(rtspUrl, CAP_FFMPEG)) {
                cout << "Reconnecting to drone..." << endl;
                waitKey(1000);
            }
            cout << "Stream restored successfully." << endl;
            continue;
        }

        if (frame.empty()) continue;

        frameCounter++;
        if (frameCounter % 2 != 0) {
            imshow("Drone Live Face Tracking & Distance", frame);
            if (waitKey(1) == 27) break; 
            continue;
        }

        cvtColor(frame, gray, COLOR_BGR2GRAY);
        equalizeHist(gray, gray); 

        vector<Rect> faces;
        faceCascade.detectMultiScale(gray, faces, 1.15, 4, CASCADE_SCALE_IMAGE, Size(40, 40));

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

        imshow("Drone Live Face Tracking & Distance", frame);

        if (waitKey(1) == 27) { 
            break;
        }
    }

    cap.release();
    destroyAllWindows();
    return 0;
}