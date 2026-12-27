plugins {
    id("com.android.application") version "8.10.1"
    id("org.jetbrains.kotlin.android") version "2.4.0"
}

android {
    namespace = "dev.descent.training"
    compileSdk = 36
    defaultConfig {
        applicationId = "dev.descent.training"
        minSdk = 33
        targetSdk = 36
        versionCode = 1
        versionName = "1"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    jvmToolchain(17)
}
