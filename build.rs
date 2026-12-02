fn main() {
    let include = std::env::var_os("DEP_PLANTBENCH_INCLUDE")
        .expect("plantbench must supply its include directory");
    cc::Build::new()
        .file("core/trialscout_core.c")
        .flag_if_supported("-std=c99")
        .warnings(true)
        .extra_warnings(true)
        .compile("trialscout_core");
    cc::Build::new()
        .cpp(true)
        .file("ml/trialscout_ml.cpp")
        .include(include)
        .std("c++17")
        .warnings(true)
        .extra_warnings(true)
        .compile("trialscout_ml");
    println!("cargo:rerun-if-changed=core");
    println!("cargo:rerun-if-changed=ml");
}
