
#include <iostream>
#include <random>
#include <cmath>
#include <optional>
#include <SFML/Graphics.hpp>

using namespace std;

int main() {

    const int N = 100000;
    int inside = 0;

    mt19937 gen(42);
    uniform_real_distribution<double> dist(0.0, 1.0);

    // Create graphics window
    const unsigned int width = 700;
    const unsigned int height = 700;

    sf::RenderWindow window(
        sf::VideoMode({width, height}),
        "Monte Carlo Simulation - Pi"
    );

    // Generate points
    sf::VertexArray points(sf::PrimitiveType::Points, N);

    for (int i = 0; i < N; i++) {

        double x = dist(gen);
        double y = dist(gen);

        bool hit = (x*x + y*y <= 1.0);

        if (hit) {
            inside++;
            points[i].color = sf::Color::Blue;
        }
        else {
            points[i].color = sf::Color::Red;
        }

        points[i].position = sf::Vector2f(
            static_cast<float>(x * width),
            static_cast<float>((1.0 - y) * height)
        );
    }

    double pi = 4.0 * inside / N;

    cout << "Estimated Pi: " << pi << endl;

    // Draw quarter-circle boundary
    sf::VertexArray circle(sf::PrimitiveType::LineStrip, 101);

    for (int i = 0; i <= 100; i++) {

        double angle = (3.141592653589793 / 2.0) * i / 100.0;

        circle[i].position = sf::Vector2f(
            static_cast<float>(cos(angle) * width),
            static_cast<float>(height - sin(angle) * height)
        );

        circle[i].color = sf::Color::Black;
    }

    // Display graph
    while (window.isOpen()) {

        while (const optional<sf::Event> event = window.pollEvent()) {

            if (event->is<sf::Event::Closed>()) {
                window.close();
            }
        }

        window.clear(sf::Color::White);

        window.draw(points);
        window.draw(circle);

        window.display();
    }

    return 0;
}
