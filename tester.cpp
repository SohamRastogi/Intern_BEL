// live feed-> yes
// face/distance detection -> no

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <numeric>
#include <chrono>

using namespace cv;
using namespace std;

class DistanceSmoother
{
private:

    vector<double> history;
    size_t maxSize;

public:

    DistanceSmoother(size_t size = 10)
        : maxSize(size)
    {
    }

    double add(double value)
    {
        history.push_back(value);

        if(history.size() > maxSize)
        {
            history.erase(history.begin());
        }

        double sum =
            accumulate(history.begin(),
                       history.end(),
                       0.0);

        return sum / history.size();
    }
};

int main()
{
    TickMeter processingTimer;

    string rtspUrl =
        "rtsp://192.168.144.25:8554/main.264";

    VideoCapture cap(rtspUrl, CAP_FFMPEG);

    if(!cap.isOpened())
    {
        cout << "Unable to open RTSP stream." << endl;
        return -1;
    }

    cout << "RTSP Connected Successfully." << endl;

    cap.set(CAP_PROP_BUFFERSIZE,1);
    cap.set(CAP_PROP_OPEN_TIMEOUT_MSEC,3000);
    cap.set(CAP_PROP_READ_TIMEOUT_MSEC,3000);


    CascadeClassifier faceCascade;

    if(!faceCascade.load("../../data/haarcascade_frontalface_default.xml"))
    {
        cout << "Cannot load Haar Cascade." << endl;
        return -1;
    }

    const double FACE_WIDTH_CM = 15.0;
    const double FOCAL_LENGTH  = 950.0;


    const double SCALE = 0.35;


    DistanceSmoother smoother(10);

  

    Mat frame;
    Mat smallFrame;
    Mat gray;

    int frameCounter = 0;

    const int SKIP = 2;

    double fps = 0.0;

    cout << "System Ready..." << endl;

    while(true)
    {

        for(int i = 0; i < 3; i++)
        {
            cap.grab();
        }

        if(!cap.retrieve(frame))
        {
            cout << "Frame read failed. Reconnecting..." << endl;

            cap.release();

            while(!cap.open(rtspUrl, CAP_FFMPEG))
            {
                cout << "Reconnect failed. Retrying..." << endl;

                waitKey(1000);
            }

            cap.set(CAP_PROP_BUFFERSIZE,1);
            cap.set(CAP_PROP_OPEN_TIMEOUT_MSEC,3000);
            cap.set(CAP_PROP_READ_TIMEOUT_MSEC,3000);

            cout << "Reconnected Successfully." << endl;

            continue;
        }

        if(frame.empty())
        {
            continue;
        }

        frameCounter++;

        if(frameCounter % SKIP != 0)
        {
            imshow("Drone Face Tracking", frame);

            char key = (char)waitKey(1);

            if(key == 27 || key == 'q')
            {
                break;
            }

            continue;
        }

        processingTimer.start();

        resize(frame,
               smallFrame,
               Size(),
               SCALE,
               SCALE,
               INTER_NEAREST);

        cvtColor(smallFrame,
                 gray,
                 COLOR_BGR2GRAY);

        vector<Rect> faces;

        faceCascade.detectMultiScale(
            gray,
            faces,
            1.30,
            5,
            CASCADE_SCALE_IMAGE,
            Size(80,80));
                    

        for(size_t i = 0; i < faces.size(); i++)
        {
            Rect r = faces[i];

            Rect face(
                (int)(r.x / SCALE),
                (int)(r.y / SCALE),
                (int)(r.width / SCALE),
                (int)(r.height / SCALE));

            rectangle(frame,
                      face,
                      Scalar(0,255,0),
                      2);

            double distanceCm =
                (FACE_WIDTH_CM * FOCAL_LENGTH) /
                (double)face.width;

            distanceCm = smoother.add(distanceCm);

            string distanceText =
                format("Dist : %.2f m",
                       distanceCm / 100.0);

            putText(frame,
                    distanceText,
                    Point(face.x,
                          face.y - 10),
                    FONT_HERSHEY_SIMPLEX,
                    0.7,
                    Scalar(0,255,0),
                    2);
        }

      
        processingTimer.stop();

        double processingTimeMs =
            processingTimer.getTimeMilli();

        processingTimer.reset();

        if(processingTimeMs > 0.0)
        {
            fps = 1000.0 / processingTimeMs;
        }

        string fpsText =
            format("FPS : %.1f",
                   fps);

        putText(frame,
                fpsText,
                Point(20,35),
                FONT_HERSHEY_SIMPLEX,
                0.8,
                Scalar(0,255,255),
                2);

        imshow("Drone Face Tracking",
               frame);

        char key =
            (char)waitKey(1);

        if(key == 27 || key == 'q')
        {
            break;
        }
    }

    cap.release();

    destroyAllWindows();

    return 0;
}