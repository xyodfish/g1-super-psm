#version 330
in vec3 vertex;
in vec3 normal;
in vec2 part;
uniform mat4 pose[35];
uniform mat4 camera;
out vec3 point;
out vec3 norm;
flat out float dark;
void main() {
    mat4 model = pose[int(part.x)];
    vec4 p = model * vec4(vertex, 1);
    point = p.xyz;
    norm = mat3(model) * normal;
    dark = part.y;
    gl_Position = camera * p;
}
