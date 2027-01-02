"""Independent shared-topology multi-camera GPU audit in a temporary project."""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
if __package__:
    from .renderer_fixture import GameFrames
else:
    from renderer_fixture import GameFrames
import infernux as inx
from infernux.compute import buffer
from infernux.core.assets import AssetManager
from infernux.lib import CameraClearFlags,ConsolePanel,SceneManager,Vector3,vec4f


OFFSET = '''import infernux.shader as shader

class LayerOffset(shader.vert):
    shader_id = "tests/shared_view/offset"
    offsets = shader.material.buffer(shader.vec4)

    def deform(self, vertex: shader.VertexData, ctx: shader.VertexContext) -> shader.VertexData:
        vertex.position_os = vertex.position_os + self.offsets[0].xyz
        return vertex
'''


MONITOR='''import infernux.shader as shader

class SharedViewMonitor(shader.fullscreen):
    shader_id = "tests/shared_view/monitor"
    hidden = True
    left = shader.input("Left", shader.Color2D)
    right = shader.input("Right", shader.Color2D)

    def main(self, uv: shader.vec2) -> shader.vec4:
        if uv.x < 0.5:
            return shader.sample_level(self.left, shader.vec2(uv.x * 2.0, uv.y), 0.0)
        return shader.sample_level(self.right, shader.vec2(uv.x * 2.0 - 1.0, uv.y), 0.0)
'''


class Monitor(inx.renderstack.RenderPipeline):
    name='Tutorial Shared Topology Monitor'
    def define_topology(self,g):
        self.builds+=1;g.set_msaa_samples(1)
        a=g.import_texture('left',self.targets[0]);b=g.import_texture('right',self.targets[1])
        color=g.create_texture('color',camera_target=True)
        g.add_pass('CompareViews').write_color(color).set_texture('left',a).set_texture('right',b).fullscreen_quad('tests/shared_view/monitor')
        g.screen_ui_overlay_section(resources={'color'});g.set_output(color)
    def render_view(self,context,camera,culling):
        self.native_id=int(context.graph_instance_id)
        assert culling.visible_object_count==0
        super().render_view(context,camera,culling)

class Router(inx.renderstack.RenderPipeline):
    name='Tutorial Shared Topology Router'
    def render(self,context,camera):
        (self.monitor if camera.camera_id==self.monitor_id else self.shared).render(context,camera)
    def dispose(self):
        self.shared.dispose();self.monitor.dispose();super().dispose()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pipeline',choices=('forward','forward_plus','deferred'),required=True);args=parser.parse_args()
    base={'forward':inx.renderstack.DefaultForwardPipeline,'forward_plus':inx.renderstack.DefaultForwardPlusPipeline,'deferred':inx.renderstack.DefaultDeferredPipeline}[args.pipeline]
    class Shared(base):
        name='Tutorial Shared Views '+args.pipeline
        def define_topology(self,g):
            self.builds+=1;super().define_topology(g)
        def render_view(self,context,camera,culling):
            self.views[camera.camera_id]={'native_id':int(context.graph_instance_id),'source_revision':int(self._standalone_desc.source_revision),'visible':int(culling.visible_object_count),'output_samples':int(context.output_samples)}
            super().render_view(context,camera,culling)
    with tempfile.TemporaryDirectory(prefix='infernux-shared-camera-') as folder:
        project=Path(folder)
        for name in ('Assets','Packages','ProjectSettings'):(project/name).mkdir()
        mesh=project/'Assets/Quad.obj';mesh.write_text('v -0.5 -0.5 0\nv 0.5 -0.5 0\nv 0.5 0.5 0\nv -0.5 0.5 0\nvn 0 0 -1\nf 1//1 3//1 2//1\nf 1//1 4//1 3//1\n',encoding='ascii')
        shader=project/'Assets/monitor.frag.py';shader.write_text(MONITOR,encoding='ascii')
        offset_shader = project/'Assets/offset.vert.py'
        offset_shader.write_text(OFFSET, encoding='ascii')
        frontend=inx.Engine();native=frontend.get_native_engine();console=ConsolePanel();router=Router()
        router.shared=Shared();router.shared.builds=0;router.shared.views={};router.shared.msaa_samples=1;router.shared.shadow_resolution=256
        if args.pipeline == 'deferred':
            # Exact comparisons across phases require an unjittered camera.
            router.shared.temporal_aa = False
        router.monitor=Monitor();router.monitor.builds=0
        proof={'scope':'Two Cameras share one Python topology but retain independent native views, culling/matrices and differently sized saved targets. Consumer depth is first; independently move each side, reverse scheduling and resize one target.','pipeline':args.pipeline,'phases':[]};failures=[];complete=False
        offsets = None
        try:
            frontend.init_renderer(160,120,str(project));frontend.resize_game_render_target(160,120)
            native.set_scene_view_visible(False);native.set_editor_fps_cap(240);native.set_editor_idle_fps(0)
            db=frontend.get_asset_database()
            imported=AssetManager.import_asset(str(mesh),database=db);assert imported,imported.error;mesh_guid=imported.guid
            imported=AssetManager.import_asset(str(shader),database=db);assert imported,imported.error
            imported = AssetManager.import_asset(str(offset_shader), database=db)
            assert imported, imported.error
            scene=SceneManager.instance().get_active_scene()
            for obj in scene.get_root_objects():scene.destroy_game_object(obj)
            cameras=[];owners=[];targets=[];objects=[]
            for i,(width,height,color,x) in enumerate(((53,29,(1,0,0,1),-.4),(97,61,(0,0,1,1),.4))):
                path=project/f'Assets/View{i}.rendertexture'
                path.write_text(json.dumps({'$type':'render_texture','size':{'width':width,'height':height},'format':'rgba16_sfloat','depth_format':'d32_sfloat','samples':1,'filter':'nearest','storage':False,'sampled_depth':args.pipeline=='deferred'}),encoding='utf-8')
                imported=AssetManager.import_asset(str(path),database=db);assert imported,imported.error
                target=inx.RenderTexture.load_by_guid(imported.guid);targets.append(target)
                owner=scene.create_game_object('View'+str(i));owner.transform.position=Vector3(0,0,-5);owners.append(owner)
                camera=owner.add_component(inx.Camera);camera.culling_mask=1<<i;camera.depth=i+1
                camera.render_to_texture=True;camera.target_texture=target
                camera.background_color=vec4f(0,0,0,1);camera.clear_flags=CameraClearFlags.SolidColor;cameras.append(camera)
                obj=scene.create_game_object('Layer'+str(i));obj.layer=i;obj.transform.position=Vector3(x,0,0);objects.append(obj)
                renderer=obj.add_component(inx.MeshRenderer);renderer.set_mesh_asset_guid(mesh_guid)
                material=inx.Material.create_unlit();material.set_color('base_color',*color)
                # An indirect draw with zero visible instances still binds its material.
                # Only the first camera owns this buffer in its render graph.
                if i == 0:
                    offsets = buffer(shape=1, dtype='float4', device='gpu',
                                     data=np.array([[.1, 0., 0., 0.]], dtype=np.float32))
                    material.vert_shader_name = 'tests/shared_view/offset'
                    material.set_buffer('offsets', offsets)
                renderer.set_material(0,material)
            owner=scene.create_game_object('Monitor');owner.transform.position=Vector3(0,0,-5);monitor=owner.add_component(inx.Camera);monitor.culling_mask=0;monitor.depth=-1;scene.main_camera=monitor
            router.monitor_id=monitor.component_id;router.monitor.targets=targets
            frontend.set_render_pipeline(router);native.set_game_camera_enabled(True)
            phases=('initial','camera_a_moved','object_b_moved','order_reversed','target_a_resized','restored',
                    'camera_a_covered','camera_a_reopened','camera_a_facing_empty_space','camera_a_returned',
                    'offset_republished','offset_restored')
            frame=0;changed=0;phase=0;ticket=None;initial=None;previous=None
            game_frames = GameFrames(native, producers=cameras, meshes=objects)
            def after_draw():
                nonlocal frame,changed,phase,ticket,initial,previous,complete
                try:
                    if not game_frames.advance():
                        return
                    frame+=1
                    if ticket is None and frame>=changed+8:ticket=frontend.request_render_target_readback(True)
                    elif ticket is not None and ticket.done:
                        pixels=ticket.result_numpy().copy().astype(np.float32);left=pixels[:,:80,:3];right=pixels[:,80:,:3]
                        if phases[phase] in ('camera_a_covered', 'camera_a_facing_empty_space'):
                            assert not left.any(), phases[phase]
                            np.testing.assert_array_equal(right, initial[:, 80:, :3])
                            proof['phases'].append({'phase': phases[phase], 'views': router.shared.views.copy()})
                            if phases[phase] == 'camera_a_covered':
                                cameras[0].culling_mask = 1
                            else:
                                owners[0].transform.position = Vector3(0,0,-5)
                            phase += 1
                            changed, ticket = frame, None
                            game_frames.mark_changed()
                            return
                        red=(left[...,0]>.9)&(left[...,1]<.02)&(left[...,2]<.02)
                        blue=(right[...,0]<.02)&(right[...,1]<.02)&(right[...,2]>.9)
                        if red.sum()<=50 or blue.sum()<=50:
                            print('Unexpected view colors '+json.dumps({'left_max':left.max(axis=(0,1)).tolist(),'right_max':right.max(axis=(0,1)).tolist(),'left_unique':np.unique(left.reshape(-1,3),axis=0).tolist()[:15],'right_unique':np.unique(right.reshape(-1,3),axis=0).tolist()[:15],'console':console._get_visible_log_snapshot(2000)}),flush=True)
                        assert red.sum()>50 and blue.sum()>50,(red.sum(),blue.sum())
                        assert not (left[...,2]>.02).any() and not (right[...,0]>.02).any(),{'left_colors':np.unique(left.reshape(-1,3),axis=0).tolist()[:12],'right_colors':np.unique(right.reshape(-1,3),axis=0).tolist()[:12]}
                        record={'phase':phases[phase],'red_pixels':int(red.sum()),'blue_pixels':int(blue.sum()),'left_centroid':float(np.where(red)[1].mean()),'right_centroid':float(np.where(blue)[1].mean()),'shared_builds':router.shared.builds,'views':router.shared.views.copy(),'monitor_id':router.monitor.native_id,'target_sizes':[[t.width,t.height] for t in targets]}
                        print(record,flush=True)
                        assert router.shared.builds==1 and router.monitor.builds==1,record
                        assert len(record['views'])==2 and all(v['visible']==1 and v['output_samples']==1 for v in record['views'].values()),record
                        assert len({v['native_id'] for v in record['views'].values()}|{record['monitor_id']})==3,record
                        assert len({v['source_revision'] for v in record['views'].values()})==1,record
                        assert not [e for e in console._get_visible_log_snapshot(2000) if e['level'] in ('ERROR','FATAL')]
                        if phase==0:initial=pixels
                        else:
                            assert record['views']==proof['phases'][0]['views'],record
                            if phase==1:
                                np.testing.assert_array_equal(pixels[:,80:],previous[:,80:]);assert record['left_centroid']<proof['phases'][0]['left_centroid']-3
                            elif phase==2:
                                np.testing.assert_array_equal(pixels[:,:80],previous[:,:80]);assert record['right_centroid']<proof['phases'][0]['right_centroid']-3
                            elif phase==3:np.testing.assert_array_equal(pixels,previous)
                            elif phase==4:np.testing.assert_array_equal(pixels[:,80:],previous[:,80:])
                            elif phases[phase] == 'offset_republished':
                                np.testing.assert_array_equal(pixels[:, 80:], initial[:, 80:])
                                assert record['left_centroid'] > proof['phases'][0]['left_centroid'] + 3
                            else:np.testing.assert_array_equal(pixels,initial)
                        proof['phases'].append(record);previous=pixels
                        if phase==len(phases)-1:complete=True;proof['passed']=True;native.exit();return
                        phase+=1
                        if phase==1:owners[0].transform.position=Vector3(.8,0,-5)
                        elif phase==2:objects[1].transform.position=Vector3(-.4,0,0)
                        elif phase==3:cameras[0].depth=4;cameras[1].depth=3;monitor.depth=5
                        elif phase==4:assert targets[0].resize(79,47)
                        elif phase == 5:
                            owners[0].transform.position=Vector3(0,0,-5);objects[1].transform.position=Vector3(.4,0,0)
                            cameras[0].depth=1;cameras[1].depth=2;monitor.depth=-1;assert targets[0].resize(53,29)
                        elif phases[phase] == 'camera_a_covered':
                            cameras[0].culling_mask = 0
                        elif phases[phase] == 'camera_a_facing_empty_space':
                            owners[0].transform.position = Vector3(100,0,-5)
                        elif phases[phase] in ('offset_republished', 'offset_restored'):
                            # Change the frozen material value while both cameras
                            # keep their graph instances and input declarations.
                            x = .9 if phases[phase] == 'offset_republished' else .1
                            offsets.set_data(np.array([[x, 0., 0., 0.]], dtype=np.float32))
                        changed=frame;ticket=None
                        game_frames.mark_changed()
                    if frame-changed>180:raise AssertionError('Shared camera audit timed out')
                except BaseException as exc:failures.append(exc);native.exit()
            native.set_post_draw_callback(after_draw);native.set_play_mode_rendering(True);native.run()
            if failures:raise failures[0]
            assert complete
        finally:
            frontend.set_render_pipeline(None)
            router.dispose()
            if offsets is not None:
                offsets.close()
            inx.compute._release_engine_resources()
            native.cleanup()
        print(json.dumps(proof,indent=2),flush=True)
        print('PASS shared-camera '+args.pipeline,flush=True)

if __name__=='__main__':main()
