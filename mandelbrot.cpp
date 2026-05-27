#include <iostream>
#include <vector>
#include <complex>
#include <chrono>
#include <fstream>
#include <omp.h> // Librería de OpenMP

using namespace std;
using namespace std::chrono;

const int WIDTH = 7680;
const int HEIGHT = 4320;
const int MAX_ITER = 1000;

const int KERNEL_SIZE = 5;
const double blurKernel[5][5] = {
    {1/273.0, 4/273.0,  7/273.0,  4/273.0,  1/273.0},
    {4/273.0, 16/273.0, 26/273.0, 16/273.0, 4/273.0},
    {7/273.0, 26/273.0, 41/273.0, 26/273.0, 7/273.0},
    {4/273.0, 16/273.0, 26/273.0, 16/273.0, 4/273.0},
    {1/273.0, 4/273.0,  7/273.0,  4/273.0,  1/273.0}
};

struct Pixel {
    unsigned char r, g, b;
};

void generateMandelbrot(vector<Pixel>& image) {
    // Directiva OpenMP: Paraleliza el bucle for externo
    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < HEIGHT; ++y) {
        for (int x = 0; x < WIDTH; ++x) {
            double c_re = (x - WIDTH / 2.0) * 4.0 / WIDTH;
            double c_im = (y - HEIGHT / 2.0) * 4.0 / WIDTH;
            
            double z_re = 0, z_im = 0;
            int iter = 0;
            
            while (z_re * z_re + z_im * z_im <= 4 && iter < MAX_ITER) {
                double temp = z_re * z_re - z_im * z_im + c_re;
                z_im = 2 * z_re * z_im + c_im;
                z_re = temp;
                iter++;
            }
            
            int index = y * WIDTH + x;
            if (iter == MAX_ITER) {
                image[index] = {0, 0, 0};
            } else {
                image[index] = {
                    static_cast<unsigned char>(iter % 256),
                    static_cast<unsigned char>((iter * 5) % 256),
                    static_cast<unsigned char>((iter * 10) % 256)
                };
            }
        }
    }
}

void applyConvolution(const vector<Pixel>& input, vector<Pixel>& output) {
    int offset = KERNEL_SIZE / 2;
    
    // Nivel 1: Paralelismo de Hilos (Reparte la imagen entre tus 12 hilos)
    #pragma omp parallel for
    for (int y = offset; y < HEIGHT - offset; ++y) {
        for (int x = offset; x < WIDTH - offset; ++x) {
            // Las variables DEBEN declararse aquí adentro para cada píxel
            double r = 0, g = 0, b = 0;
            
            // Nivel 2: Vectorización SIMD (Empaqueta las operaciones matemáticas del kernel)
            #pragma omp simd reduction(+:r,g,b) collapse(2)
            for (int ky = -offset; ky <= offset; ++ky) {
                for (int kx = -offset; kx <= offset; ++kx) {
                    int pixelIndex = (y + ky) * WIDTH + (x + kx);
                    double weight = blurKernel[ky + offset][kx + offset];
                    
                    r += input[pixelIndex].r * weight;
                    g += input[pixelIndex].g * weight;
                    b += input[pixelIndex].b * weight;
                }
            }
            
            int outIndex = y * WIDTH + x;
            output[outIndex] = {
                static_cast<unsigned char>(min(max(int(r), 0), 255)),
                static_cast<unsigned char>(min(max(int(g), 0), 255)),
                static_cast<unsigned char>(min(max(int(b), 0), 255))
            };
        }
    }
}

void savePPM(const string& filename, const vector<Pixel>& image) {
    ofstream file(filename, ios::binary);
    file << "P6\n" << WIDTH << " " << HEIGHT << "\n255\n";
    file.write(reinterpret_cast<const char*>(image.data()), image.size() * sizeof(Pixel));
    file.close();
}

void calculateHistogramReduction(const vector<Pixel>& image) {
    int histogram[256] = {0};

    // Usamos reduction sobre el arreglo para evitar exclusión mutua y false sharing
    #pragma omp parallel for reduction(+:histogram[:256])
    for (size_t i = 0; i < image.size(); ++i) {
        int colorValue = image[i].r;
        histogram[colorValue]++; // Ya no necesitamos atomic
    }

    cout << "Pixeles puros oscuros (R=0): " << histogram[0] << endl;
}

int main() {
    vector<Pixel> image1(WIDTH * HEIGHT);
    vector<Pixel> image2(WIDTH * HEIGHT);

    cout << "Usando " << omp_get_max_threads() << " hilos de ejecucion." << endl;

    cout << "Iniciando Tarea A: Generacion de Mandelbrot 8K (OpenMP)..." << endl;
    auto startA = high_resolution_clock::now();
    generateMandelbrot(image1);
    auto endA = high_resolution_clock::now();
    auto durationA = duration_cast<milliseconds>(endA - startA);
    cout << "Tiempo Tarea A: " << durationA.count() << " ms\n" << endl;

    cout << "Iniciando Tarea B: Filtro de Convolucion 2D (OpenMP)..." << endl;
    auto startB = high_resolution_clock::now();
    applyConvolution(image1, image2);
    auto endB = high_resolution_clock::now();
    auto durationB = duration_cast<milliseconds>(endB - startB);
    cout << "Tiempo Tarea B: " << durationB.count() << " ms\n" << endl;
    
    cout << "Tiempo Total: " << durationA.count() + durationB.count() << " ms\n" << endl;

    cout << "Calculando Histograma (Atomic)..." << endl;
    auto startH = high_resolution_clock::now();
    calculateHistogramReduction(image2);
    auto endH = high_resolution_clock::now();
    auto durationH = duration_cast<milliseconds>(endH - startH);
    cout << "Tiempo Histograma: " << durationH.count() << " ms\n" << endl;

    savePPM("output/mandelbrot_filtered.ppm", image2);

    return 0;
}