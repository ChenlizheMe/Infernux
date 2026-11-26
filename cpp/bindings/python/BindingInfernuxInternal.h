#pragma once
/**
 * @file BindingInfernuxInternal.h
 * @brief Internal sub-registration hooks for Infernux Python bindings.
 */

#include "Infernux.h"
#include <pybind11/pybind11.h>
#include <stdexcept>

namespace infernux::infernux_binding
{

inline InxRenderer &RequireRenderer(Infernux &engine)
{
    auto *renderer = engine.GetRenderer();
    if (!renderer)
        throw std::logic_error("Renderer configuration requires an initialized graphical Engine");
    return *renderer;
}

void BindInfernuxParticleTypes(pybind11::module_ &m);
void BindInfernuxParticleMethods(pybind11::class_<Infernux> &cls);

void BindInfernuxEditorAndUITypes(pybind11::module_ &m);
void BindInfernuxEditorAndUIMethods(pybind11::class_<Infernux> &cls);
void BindInfernuxGizmoGeometryHelpers(pybind11::module_ &m);

} // namespace infernux::infernux_binding
