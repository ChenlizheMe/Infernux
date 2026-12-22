import inx_camera;

struct ObjectTransform
{
    column_major float4x4 model;
};
INX_ROOT_CONSTANTS ConstantBuffer<ObjectTransform> object_transform;

[shader("vertex")]
float4 vertex_main(float3 position : POSITION0) : SV_Position
{
    float4 projected = mul(inx_view.projection, mul(inx_view.view, mul(object_transform.model, float4(position, 1.0))));
    projected.y = -projected.y;
    return projected;
}

[shader("fragment")]
float4 fragment_main() : SV_Target0
{
    return float4(1.0);
}
