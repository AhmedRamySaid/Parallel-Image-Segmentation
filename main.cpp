#include <cstdio>
#include "include/image_io.h"
#include <filesystem>

int main() {
    const char* in_path  = "data/input/Mushroom.jpg";
    const char* out_path = "data/output/Mushroom.png";

    int width, height;
    uint8_t* image = input_image(&width, &height, in_path);
    if (!image) {
        return 1;
    }

    if (!create_image(image, width, height, out_path)) {
        free_image(image);
        return 1;
    }
    printf("Saved %s\n", out_path);

    free_image(image);
    return 0;
}